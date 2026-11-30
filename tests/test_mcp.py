import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "tests" / "fake_mcp.py")
AVAILABLE = (sys.version_info >= (3, 11)
             and importlib.util.find_spec("mcp") is not None
             and importlib.util.find_spec("jsonschema") is not None)


@unittest.skipUnless(AVAILABLE, "optional MCP dependencies require Python 3.11+")
class MCPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / "config.json"
        self.server = {"command": sys.executable, "args": [FAKE],
                       "env": {"MCP_TEST_STATE": str(self.root)},
                       "allowed_tools": ["echo", "failure", "slow", "crash", "typed"], "timeout": 5}
        self.save()

    def save(self):
        self.config.write_text(json.dumps({"mcp_servers": {"local": self.server}}))

    def cli(self, *args, input_text=None):
        return subprocess.run([sys.executable, "-m", "moirai.mcp_cli", "--config",
                               str(self.config), *args], cwd=ROOT, input=input_text,
                              capture_output=True, text=True, timeout=20)

    def test_discovery_and_explicit_call_close_server(self):
        listed = self.cli("list", "local")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        tools = json.loads(listed.stdout)["tools"]
        self.assertEqual({tool["name"] for tool in tools}, {"echo", "failure", "slow", "crash", "typed"})
        self.assertTrue(all(tool["allowed"] for tool in tools))
        self.assertEqual(len(json.loads(listed.stdout)["processes"]), 1)
        self.assertTrue((self.root / "stopped").exists())
        self.assertFalse(json.loads(listed.stdout)["processes"][0]["running"])
        (self.root / "stopped").unlink()
        result = self.cli("call", "local", "echo", "--arguments", '{"text":"hello"}',
                          "--confirm", "CALL local/echo")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("echo: hello", json.dumps(json.loads(result.stdout)))
        self.assertEqual((self.root / "calls").read_text(), "hello\n")
        self.assertTrue((self.root / "stopped").exists())
        self.assertFalse(json.loads(result.stdout)["processes"][0]["running"])

    def test_registry_lists_servers_without_secret_values(self):
        self.server["env"] = {"MCP_TEST_STATE": str(self.root),
                              "API_TOKEN": "must-not-appear"}
        self.server["allowed_tools"] = ["echo"]
        self.save()
        result = self.cli("registry")
        self.assertEqual(result.returncode, 0, result.stderr)
        listed = json.loads(result.stdout)
        self.assertEqual(listed["servers"]["local"]["environment_keys"],
                         ["API_TOKEN", "MCP_TEST_STATE"])
        self.assertNotIn("must-not-appear", result.stdout)
        self.assertEqual(listed["servers"]["local"]["allowed_tools"], ["echo"])

    def test_registry_rejects_ambiguous_names_and_unallowed_namespace(self):
        from moirai.mcp_cli import MCPCommandError
        from moirai.mcp_registry import MCPRegistry

        with self.assertRaisesRegex(MCPCommandError, "cannot contain"):
            MCPRegistry({"mcp_servers": {"local/other": self.server}})
        registry = MCPRegistry({"mcp_servers": {"local": self.server}})
        self.assertEqual(registry.validate_namespaced_tool("local/echo"),
                         ("local", "echo"))
        with self.assertRaisesRegex(MCPCommandError, "allowed_tools"):
            registry.validate_namespaced_tool("local/unknown")

    def test_registry_preflights_all_servers_before_any_start(self):
        config = {"mcp_servers": {
            "local": self.server,
            "broken": dict(self.server, timeout=0),
        }}
        self.config.write_text(json.dumps(config))
        result = self.cli("registry")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("timeout", result.stderr)
        self.assertFalse((self.root / "pid").exists())

    def test_interactive_confirmation_keeps_stdout_as_json(self):
        result = self.cli("call", "local", "echo", "--arguments", '{"text":"hello"}',
                          input_text="CALL local/echo\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("result", json.loads(result.stdout))

    def test_unapproved_or_invalid_calls_do_not_run(self):
        denied = self.cli("call", "local", "unlisted", "--arguments", "{}",
                          "--confirm", "CALL local/unlisted")
        self.assertNotEqual(denied.returncode, 0)
        self.assertFalse((self.root / "pid").exists())
        rejected = self.cli("call", "local", "echo", "--arguments", '{"text":"x"}',
                            "--confirm", "wrong")
        self.assertNotEqual(rejected.returncode, 0)
        self.assertFalse((self.root / "pid").exists())
        malformed = self.cli("call", "local", "echo", "--arguments", '{"text":',
                             "--confirm", "CALL local/echo")
        self.assertNotEqual(malformed.returncode, 0)
        self.assertFalse((self.root / "pid").exists())
        invalid = self.cli("call", "local", "echo", "--arguments", '{"text":123}',
                           "--confirm", "CALL local/echo")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("invalid", invalid.stderr)
        self.assertFalse((self.root / "calls").exists())
        self.assertTrue((self.root / "stopped").exists())

    def test_tool_error_and_timeout_are_reported(self):
        failed = self.cli("call", "local", "failure", "--arguments", "{}",
                          "--confirm", "CALL local/failure")
        self.assertNotEqual(failed.returncode, 0)
        self.assertTrue(json.loads(failed.stdout)["result"]["isError"])
        self.server["timeout"] = 1
        self.save()
        timeout = self.cli("call", "local", "slow", "--arguments", "{}",
                           "--confirm", "CALL local/slow")
        self.assertNotEqual(timeout.returncode, 0)
        self.assertIn("timed out", timeout.stderr)
        self.assertIn("may have executed", timeout.stderr)
        pid = int((self.root / "pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_server_crash_during_call_reports_uncertain_outcome(self):
        result = self.cli("call", "local", "crash", "--arguments", "{}",
                          "--confirm", "CALL local/crash")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("may have executed", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_interrupted_server_start_leaves_no_child(self):
        process = subprocess.Popen(
            [sys.executable, "-m", "moirai.mcp_cli", "--config", str(self.config),
             "list", "local"], cwd=ROOT, stdout=subprocess.PIPE,
             stderr=subprocess.PIPE, text=True)
        time.sleep(0.2)
        deadline = time.monotonic() + 5
        while not (self.root / "pid").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue((self.root / "pid").exists())
        child_pid = int((self.root / "pid").read_text())
        process.terminate()
        process.communicate(timeout=10)
        self.assertIsNotNone(process.poll())
        with self.assertRaises(ProcessLookupError):
            os.kill(child_pid, 0)

    def test_invalid_configuration_and_start_failure_are_visible(self):
        self.server["timeout"] = 0
        self.save()
        invalid = self.cli("list", "local")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("timeout", invalid.stderr)
        self.server["timeout"] = 5
        self.server["command"] = str(self.root / "missing")
        self.save()
        missing = self.cli("list", "local")
        self.assertNotEqual(missing.returncode, 0)
        self.assertTrue(missing.stderr)
        self.server["command"] = sys.executable
        self.server["args"] = ["-c", "import sys; sys.exit(7)"]
        self.save()
        crashed = self.cli("list", "local")
        self.assertNotEqual(crashed.returncode, 0)
        self.assertNotIn("Traceback", crashed.stderr)

    def test_paginated_discovery_and_repeated_cursor(self):
        import anyio
        from mcp.types import Tool
        from moirai.mcp_cli import MCPCommandError, _discover

        one = Tool(name="one", inputSchema={"type": "object"})
        two = Tool(name="two", inputSchema={"type": "object"})

        class FakeClient:
            async def list_tools(self, *, cursor, cache_mode):
                if cursor is None:
                    return SimpleNamespace(tools=[one], next_cursor="next")
                return SimpleNamespace(tools=[two], next_cursor=None)

        tools = anyio.run(_discover, FakeClient())
        self.assertEqual(set(tools), {"one", "two"})

        class RepeatedCursor:
            async def list_tools(self, *, cursor, cache_mode):
                return SimpleNamespace(tools=[], next_cursor="next")

        repeated = RepeatedCursor()
        with self.assertRaisesRegex(MCPCommandError, "repeated"):
            anyio.run(_discover, repeated)

    def test_sigterm_stops_server_during_tool_call(self):
        process = subprocess.Popen(
            [sys.executable, "-m", "moirai.mcp_cli", "--config", str(self.config),
             "call", "local", "slow", "--arguments", "{}", "--confirm", "CALL local/slow"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def cleanup():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        self.addCleanup(cleanup)
        deadline = time.monotonic() + 10
        while not (self.root / "running").exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                break
            time.sleep(0.05)
        self.assertTrue((self.root / "running").exists())
        pid = int((self.root / "pid").read_text())
        os.kill(process.pid, signal.SIGTERM)
        _, stderr = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 130, stderr)
        self.assertIn("interrupted", stderr)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_concurrent_stdio_operations_fail_before_patching_sdk(self):
        from moirai import mcp_cli

        acquired = mcp_cli._STDIO_PATCH_LOCK.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            self.assertFalse(mcp_cli._STDIO_PATCH_LOCK.acquire(blocking=False))
        finally:
            mcp_cli._STDIO_PATCH_LOCK.release()

    def test_external_schema_references_do_not_fetch(self):
        from moirai.mcp_cli import MCPCommandError, _validate_arguments

        schema = {"type": "object", "$ref": "https://example.invalid/schema"}
        with self.assertRaises(MCPCommandError):
            _validate_arguments(SimpleNamespace(input_schema=schema), {})


class MCPOptionalTests(unittest.TestCase):
    def test_missing_dependency_is_reported_without_starting_server(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "config.json"
            config.write_text(json.dumps({"mcp_servers": {
                "local": {"command": str(Path(root) / "must-not-run")}}}))
            result = subprocess.run([sys.executable, "-S", "-m", "moirai.mcp_cli",
                                     "--config", str(config), "list", "local"],
                                    cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("optional requirements-mcp.txt", result.stderr)


if __name__ == "__main__":
    unittest.main()
