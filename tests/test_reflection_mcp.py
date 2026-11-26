"""The C reflection scratchpad (build/moirai-reflection) over MCP stdio."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK_AVAILABLE = sys.version_info >= (3, 11) and importlib.util.find_spec("mcp") is not None
PREVIEW_CHARS = 120
CLANG = ["xcrun", "--sdk", "macosx", "clang"] if sys.platform == "darwin" else ["cc"]
SANITIZER = {"asan": ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-g"],
             "tsan": ["-fsanitize=thread", "-g"]}.get(os.environ.get("MOIRAI_SANITIZE", ""), [])
FLAGS = ["-std=c99", "-D_POSIX_C_SOURCE=200809L", "-D_DARWIN_C_SOURCE", "-D_DEFAULT_SOURCE", "-O1"] + SANITIZER
INITIALIZE = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": "test", "version": "1"}}}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def build(directory, name, sources):
    binary = os.path.join(directory, name)
    subprocess.run(CLANG + FLAGS + [str(ROOT / "src" / source) if "/" not in source else str(ROOT / source)
                                    for source in sources] + ["-o", binary, "-lm"],
                   check=True, capture_output=True)
    return binary


class Scratchpad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build_dir = tempfile.mkdtemp()
        cls.binary = build(cls.build_dir, "moirai-reflection",
                           ["reflection_mcp.c", "json.c", "buf.c"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.build_dir, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "reflection.json"
        self.flags = []

    def exchange(self, messages, flags=None, path=None):
        """Sends JSON-RPC messages to a fresh server and returns its replies."""
        command = [self.binary, "--state-file", str(path or self.state)] + (flags or self.flags)
        run = subprocess.run(command, input="".join(json.dumps(m) + "\n" for m in messages),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        return [json.loads(line) for line in run.stdout.splitlines()]

    def call(self, operation, **arguments):
        """One tool call in its own server process, as Moirai makes them."""
        reply = self.exchange([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "reflection_scratchpad",
            "arguments": dict(operation=operation, **arguments)}}])[0]["result"]
        if reply["isError"]:
            return None, reply["content"][0]["text"]
        self.assertEqual(json.loads(reply["content"][0]["text"]), reply["structuredContent"])
        return reply["structuredContent"], None

    def ok(self, operation, **arguments):
        result, error = self.call(operation, **arguments)
        self.assertIsNone(error)
        return result

    def fails(self, pattern, operation, **arguments):
        result, error = self.call(operation, **arguments)
        self.assertIsNone(result)
        self.assertRegex(error, pattern)

    def age(self, candidate_id, seconds):
        data = json.loads(self.state.read_text(encoding="utf-8"))
        data["candidates"][candidate_id]["updated_at"] -= seconds
        self.state.write_text(json.dumps(data), encoding="utf-8")
        self.state.chmod(0o600)

    def test_put_get_list_and_delete_across_processes(self):
        first = self.ok("put", candidate_id="draft-1", content="first candidate")
        self.assertEqual({key: first[key] for key in ("candidate_id", "revision", "stored", "replaced", "chars")},
                         {"candidate_id": "draft-1", "revision": 1, "stored": True, "replaced": False,
                          "chars": 15})
        self.assertIn(first["expires_in_seconds"], (3599, 3600))
        self.assertEqual(self.ok("put", candidate_id="draft-2", content="revised candidate")["revision"], 2)
        self.assertEqual([item["preview"] for item in self.ok("list")["candidates"]],
                         ["first candidate", "revised candidate"])
        self.assertEqual(self.ok("get", candidate_id="draft-2")["content"], "revised candidate")
        again = self.ok("put", candidate_id="draft-2", content="second revision")
        self.assertEqual((again["replaced"], again["revision"]), (True, 3))
        self.assertEqual(self.ok("delete", candidate_id="draft-1"), {"candidate_id": "draft-1", "deleted": True})
        self.assertEqual([item["candidate_id"] for item in self.ok("list")["candidates"]], ["draft-2"])
        self.assertEqual(self.state.stat().st_mode & 0o777, 0o600)
        self.fails("not found", "get", candidate_id="draft-1")
        self.fails("not found", "delete", candidate_id="draft-1")

    def test_list_returns_summaries_not_full_drafts(self):
        text = "x" * 5000
        self.ok("put", candidate_id="long", content=text)
        (item,) = self.ok("list")["candidates"]
        self.assertEqual((item["chars"], item["preview"]), (5000, "x" * PREVIEW_CHARS))
        self.assertNotIn("content", item)
        self.assertEqual(self.ok("get", candidate_id="long")["content"], text)
        self.age("long", 600)
        self.assertIn(self.ok("get", candidate_id="long")["expires_in_seconds"], (3000, 3001))

    def test_counts_and_truncates_by_code_point(self):
        text = "é😀" * 100 + "tail"
        stored = self.ok("put", candidate_id="u", content=text)
        self.assertEqual(stored["chars"], 204)
        (item,) = self.ok("list")["candidates"]
        self.assertEqual(item["preview"], text[:PREVIEW_CHARS])
        self.assertEqual(self.ok("get", candidate_id="u")["content"], text)
        quotes = 'quote " backslash \\ tab \t newline \n control \x01'
        self.ok("put", candidate_id="q", content=quotes)
        self.assertEqual(self.ok("get", candidate_id="q")["content"], quotes)

    def test_clear_and_blank_content(self):
        self.ok("put", candidate_id="a", content="one")
        self.ok("put", candidate_id="b", content="two")
        self.assertEqual(self.ok("clear"), {"cleared": 2})
        self.assertEqual(self.ok("list")["candidates"], [])
        self.assertEqual(self.ok("clear"), {"cleared": 0})
        self.assertEqual(self.ok("put", candidate_id="c", content="three")["revision"], 3)
        for blank in ("", "  \n"):
            self.fails("required", "put", candidate_id="a", content=blank)

    def test_limits_expiry_and_invalid_state(self):
        self.flags = ["--max-candidates", "1", "--max-text-chars", "4", "--ttl-seconds", "10"]
        self.ok("put", candidate_id="one", content="four")
        self.fails("exceeds", "put", candidate_id="one", content="five!")
        self.fails("limit", "put", candidate_id="two", content="x")
        self.age("one", 11)
        self.assertEqual(self.ok("list")["candidates"], [])
        self.state.write_text("{", encoding="utf-8")
        self.fails("invalid", "list")
        self.state.write_text(json.dumps({"next_revision": 1, "candidates": {
            "a": {"content": "x", "revision": 5, "updated_at": 1}}}), encoding="utf-8")
        self.fails("invalid", "list")
        self.state.write_text(json.dumps({"next_revision": 2, "candidates": {
            "../a": {"content": "x", "revision": 1, "updated_at": time.time()}}}), encoding="utf-8")
        self.fails("invalid", "list")

    def test_reads_state_written_by_the_python_server(self):
        legacy = {"next_revision": 3, "candidates": {
            "old": {"content": "caf\u00e9 \ud83d\ude00", "revision": 2, "updated_at": time.time()}}}
        self.state.write_text(json.dumps(legacy, ensure_ascii=True, separators=(",", ":")), encoding="utf-8")
        self.state.chmod(0o600)
        self.assertEqual(self.ok("get", candidate_id="old")["content"], "café 😀")
        self.assertEqual(self.ok("put", candidate_id="new", content="x")["revision"], 3)

    def test_rejects_bad_ids_and_arguments(self):
        for candidate_id in ("../outside", "", "has spaces", "x" * 65):
            self.fails("candidate_id", "put", candidate_id=candidate_id, content="text")
        self.fails("candidate_id", "get", candidate_id="a/b")
        self.fails("operation", "explode")
        reply = self.exchange([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "reflection_scratchpad", "arguments": {"operation": "list", "extra": 1}}}])[0]
        self.assertTrue(reply["result"]["isError"])

    def test_refuses_symlinked_shared_or_oversized_state(self):
        self.ok("put", candidate_id="a", content="one")
        outside = Path(self.tmp.name) / "outside.json"
        shutil.copy(self.state, outside)
        outside.chmod(0o600)
        link = Path(self.tmp.name) / "link.json"
        link.symlink_to(outside)
        reply = self.exchange([{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "reflection_scratchpad", "arguments": {"operation": "list"}}}], path=link)[0]
        self.assertTrue(reply["result"]["isError"])
        self.assertIn("private", reply["result"]["content"][0]["text"])
        self.state.chmod(0o644)
        self.fails("private", "list")
        self.state.chmod(0o600)
        self.state.write_text(" " * (8 * (16000 * 12 + 256) + 4097), encoding="utf-8")
        self.state.chmod(0o600)
        self.fails("invalid", "list")

    def test_refuses_symlinked_lock_file(self):
        target = Path(self.tmp.name) / "victim"
        target.write_text("keep", encoding="utf-8")
        Path(str(self.state) + ".lock").symlink_to(target)
        self.fails("private", "put", candidate_id="a", content="one")
        self.assertEqual(target.read_text(encoding="utf-8"), "keep")

    def test_creates_missing_parent_directories_privately(self):
        nested = Path(self.tmp.name) / "a" / "b" / "state.json"
        self.exchange([INITIALIZE, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "reflection_scratchpad",
            "arguments": {"operation": "put", "candidate_id": "x", "content": "y"}}}], path=nested)
        self.assertTrue(nested.exists())
        self.assertEqual(nested.parent.stat().st_mode & 0o777, 0o700)

    def test_rejects_unreasonable_limits_and_usage(self):
        for flags in (["--max-candidates", "0"], ["--max-candidates", "33"], ["--max-text-chars", "50001"],
                      ["--ttl-seconds", "86401"], ["--ttl-seconds", "x"]):
            run = subprocess.run([self.binary, "--state-file", str(self.state)] + flags,
                                 capture_output=True, text=True, input="")
            self.assertEqual(run.returncode, 1, flags)
            self.assertIn("must be an integer", run.stderr)
        for command in ([], ["--state-file"], ["--bogus", "1"]):
            self.assertEqual(subprocess.run([self.binary] + command, capture_output=True, input="",
                                            text=True).returncode, 2, command)

    def test_protocol_lifecycle_and_errors(self):
        replies = self.exchange([
            INITIALIZE, INITIALIZED,
            {"jsonrpc": "2.0", "id": "p", "method": "ping"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 5, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}},
            {"jsonrpc": "2.0", "id": [1], "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/unknown"},
        ])
        by_id = {json.dumps(reply["id"]): reply for reply in replies}
        self.assertEqual(len(replies), 7)  # the two notifications get no reply
        initialized = by_id["0"]["result"]
        self.assertEqual(initialized["protocolVersion"], "2025-06-18")
        self.assertEqual(initialized["serverInfo"]["name"], "moirai-reflection")
        self.assertEqual(initialized["capabilities"], {"tools": {"listChanged": False}})
        self.assertEqual(by_id['"p"']["result"], {})
        (tool,) = by_id["2"]["result"]["tools"]
        self.assertEqual(tool["name"], "reflection_scratchpad")
        self.assertEqual(tool["inputSchema"]["properties"]["operation"]["enum"],
                         ["put", "get", "list", "delete", "clear"])
        self.assertEqual(tool["inputSchema"]["required"], ["operation"])
        self.assertEqual(by_id["3"]["error"]["code"], -32601)
        self.assertEqual(by_id["4"]["error"]["code"], -32602)
        self.assertEqual(by_id["5"]["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(by_id["null"]["error"]["code"], -32600)

    def test_malformed_and_oversized_messages_do_not_stop_the_server(self):
        command = [self.binary, "--state-file", str(self.state)]
        stdin = "not json\n[1,2]\n" + "x" * (1024 * 1024 + 10) + "\n" + json.dumps(
            {"jsonrpc": "2.0", "id": 9, "method": "ping"}) + "\n"
        run = subprocess.run(command, input=stdin, capture_output=True, text=True, timeout=30)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual([r.get("error", {}).get("code") for r in replies], [-32700, -32600, -32600, None])
        self.assertEqual(replies[-1], {"jsonrpc": "2.0", "id": 9, "result": {}})

    @unittest.skipUnless(SDK_AVAILABLE, "optional MCP dependencies require Python 3.11+")
    def test_python_sdk_client_round_trip(self):
        import anyio
        from mcp import Client, StdioServerParameters

        params = StdioServerParameters(command=self.binary, args=["--state-file", str(self.state)])

        async def run():
            async with Client(params, read_timeout_seconds=20) as client:
                tools = (await client.list_tools()).tools
                self.assertEqual([tool.name for tool in tools], ["reflection_scratchpad"])
                put = await client.call_tool("reflection_scratchpad", {
                    "operation": "put", "candidate_id": "draft", "content": "Check this answer."})
                self.assertFalse(put.is_error, str(put))
                listed = await client.call_tool("reflection_scratchpad", {"operation": "list"})
                self.assertEqual(listed.structured_content["candidates"][0]["preview"], "Check this answer.")
                invalid = await client.call_tool("reflection_scratchpad", {
                    "operation": "get", "candidate_id": "../outside"})
                self.assertTrue(invalid.is_error)

        anyio.run(run)

    def test_native_mcp_client_validates_and_calls(self):
        driver = build(self.build_dir, "mcp_tool", ["tests/mcp_tool.c", "src/mcp.c", "src/proc.c",
                                                    "src/schema.c", "src/json.c", "src/buf.c"])
        config = json.dumps({"mcp_servers": {"reflection": {
            "command": self.binary, "args": ["--state-file", str(self.state)], "env": {},
            "allowed_tools": ["reflection_scratchpad"], "timeout": 20}}})

        def run(*arguments):
            return subprocess.run([driver, config, "reflection", *arguments], capture_output=True,
                                  text=True, timeout=60)

        listed = run()
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(json.loads(listed.stdout)["tools"][0]["name"], "reflection_scratchpad")
        put = run("reflection_scratchpad", json.dumps(
            {"operation": "put", "candidate_id": "d", "content": "hello"}))
        self.assertEqual(put.returncode, 0, put.stderr)
        self.assertFalse(json.loads(put.stdout)["result"]["isError"])
        bad = run("reflection_scratchpad", json.dumps({"operation": "explode"}))
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("allowed values", bad.stderr)
        self.assertEqual(self.ok("get", candidate_id="d")["content"], "hello")


if __name__ == "__main__":
    unittest.main()
