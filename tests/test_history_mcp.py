import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from moirai import history, history_mcp
from moirai.conversation import Conversation
from moirai.ownership import OwnershipError


ROOT = Path(__file__).resolve().parents[1]
SESSION = "1234567890ABCDEF"
AVAILABLE = (sys.version_info >= (3, 11) and importlib.util.find_spec("mcp") is not None)
LIVE_MODEL = os.environ.get("MOIRAI_TEST_EMBEDDING_MODEL")
NATIVE_BIN = os.environ.get("MOIRAI_TEST_MINILM_BIN")
NATIVE_WEIGHTS = os.environ.get("MOIRAI_TEST_MINILM_WEIGHTS")


class HistoryMCPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.owners = self.root / "owners"
        self.owners.mkdir(mode=0o700)
        self.directory = self.owners / SESSION
        self.directory.mkdir(mode=0o700)
        conversation = Conversation(str(self.owners), SESSION, create=True)
        conversation.data["messages"] = [
            {"role": "user", "content": "The feline sleeps on a couch. " + "x" * 4100},
            {"role": "assistant", "content": "The engine emits control frames."},
        ]
        conversation.begin("secret unfinished turn", True)
        conversation.close()
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"ownership_root": str(self.owners)}))
        history.rebuild(str(self.owners), SESSION)
        self.reader = history_mcp.HistoryReader(str(self.owners), SESSION)

    def change_message(self):
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        conversation.data["messages"][0]["content"] = "changed"
        conversation.save()
        conversation.close()

    def test_scoped_search_and_bounded_snapshot_retrieval(self):
        result = self.reader.search(SESSION.lower(), "feline", 1)
        self.assertEqual(result["conversation_id"], SESSION)
        self.assertEqual(result["results"][0]["message_index"], 0)
        self.assertIn("untrusted", result["content_notice"])
        digest = result["snapshot_sha256"]
        first = self.reader.get_message(SESSION, 0, digest, 0, 4000)
        self.assertEqual(len(first["content"]), 4000)
        self.assertEqual(first["next_offset"], 4000)
        last = self.reader.get_message(SESSION, 0, digest, first["next_offset"], 4000)
        self.assertIsNone(last["next_offset"])
        self.assertEqual(first["content"] + last["content"],
                         "The feline sleeps on a couch. " + "x" * 4100)
        self.assertEqual(self.reader.search(SESSION, "unfinished", 10)["results"], [])
        for operation in (lambda: self.reader.search("0000000000000000", "feline", 1),
                          lambda: self.reader.get_message(SESSION, 0, digest, 0, 4001),
                          lambda: self.reader.get_message(SESSION, True, digest, 0, 1),
                          lambda: self.reader.get_message(SESSION, 2, digest, 0, 1)):
            with self.assertRaises(OwnershipError):
                operation()
        self.change_message()
        with self.assertRaisesRegex(OwnershipError, "changed since search"):
            self.reader.get_message(SESSION, 0, digest, 0, 100)
        with self.assertRaisesRegex(OwnershipError, "stale"):
            self.reader.search(SESSION, "feline", 1)

    def test_rejects_changes_between_search_and_reference(self):
        snapshot = history._snapshot(str(self.directory), SESSION)
        with mock.patch.object(history, "_snapshot", side_effect=[
                snapshot, snapshot, snapshot, ([], "changed")]):
            with self.assertRaisesRegex(OwnershipError, "changed during search"):
                self.reader.search(SESSION, "feline", 1)

    def test_missing_dependency_is_reported(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "moirai.history_mcp", "--config",
             str(self.config), "--conversation-id", SESSION], cwd=ROOT,
            capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("optional requirements-mcp.txt", result.stderr)

    @unittest.skipUnless(AVAILABLE, "optional MCP dependencies require Python 3.11+")
    def test_stdio_tools_scope_retrieval_and_errors(self):
        import anyio
        from mcp import Client, StdioServerParameters

        params = StdioServerParameters(
            command=sys.executable, cwd=str(ROOT),
            args=["-m", "moirai.history_mcp", "--config", str(self.config),
                  "--conversation-id", SESSION])

        async def run():
            async with Client(params, read_timeout_seconds=20) as client:
                tools = (await client.list_tools()).tools
                self.assertEqual({tool.name for tool in tools},
                                 {"history_search", "history_get_message"})
                self.assertTrue(all(tool.annotations.read_only_hint for tool in tools))
                result = await client.call_tool(
                    "history_search", {"conversation_id": SESSION, "query": "feline"})
                self.assertFalse(result.is_error, str(result))
                data = result.structured_content
                self.assertEqual(data["results"][0]["message_index"], 0)
                self.assertIn("untrusted", data["content_notice"])
                reference = {"conversation_id": SESSION, "message_index": 0,
                             "snapshot_sha256": data["snapshot_sha256"], "max_chars": 40}
                source = await client.call_tool("history_get_message", reference)
                self.assertFalse(source.is_error, str(source))
                self.assertTrue(source.structured_content["content"].startswith(
                    "The feline sleeps on a couch."))
                for arguments in (
                        {"conversation_id": "0000000000000000", "query": "feline"},
                        {"conversation_id": SESSION, "query": "feline", "limit": 51},
                        {"conversation_id": SESSION, "query": '"unterminated'},
                        dict(reference, max_chars=4001),
                        dict(reference, message_index=True)):
                    name = "history_search" if "query" in arguments else "history_get_message"
                    invalid = await client.call_tool(name, arguments)
                    self.assertTrue(invalid.is_error, str(invalid))
                self.change_message()
                stale = await client.call_tool("history_get_message", reference)
                self.assertTrue(stale.is_error)
                self.assertIn("changed since search", str(stale))
                (self.directory / history.INDEX_NAME).unlink()
                missing = await client.call_tool(
                    "history_search", {"conversation_id": SESSION, "query": "feline"})
                self.assertTrue(missing.is_error)
                self.assertIn("index is missing", str(missing))

        anyio.run(run)

    @unittest.skipUnless(AVAILABLE, "optional MCP dependencies require Python 3.11+")
    def test_explicit_moirai_mcp_cli_calls_history_server(self):
        config = self.root / "client.json"
        config.write_text(json.dumps({"mcp_servers": {"history": {
            "command": sys.executable,
            "args": ["-m", "moirai.history_mcp", "--config", str(self.config),
                     "--conversation-id", SESSION],
            "cwd": str(ROOT), "allowed_tools": ["history_search"], "timeout": 20,
        }}}))
        arguments = json.dumps({"conversation_id": SESSION, "query": "feline"})
        result = subprocess.run(
            [sys.executable, "-m", "moirai.mcp_cli", "--config", str(config), "call",
             "history", "history_search", "--arguments", arguments,
             "--confirm", "CALL history/history_search"], cwd=ROOT, capture_output=True,
            text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)["result"]["structuredContent"]
        self.assertEqual(data["results"][0]["message_index"], 0)
        self.assertIn("untrusted", data["content_notice"])

    @unittest.skipUnless(AVAILABLE and LIVE_MODEL,
                         "set MOIRAI_TEST_EMBEDDING_MODEL and install MCP dependencies")
    def test_real_semantic_mcp_search(self):
        import anyio
        from mcp import Client, StdioServerParameters
        from moirai import history_vectors

        providers = [("python", [])]
        if NATIVE_BIN and NATIVE_WEIGHTS:
            providers.append(("native", ["--provider", "native", "--native-bin", NATIVE_BIN,
                                         "--native-weights", NATIVE_WEIGHTS]))
        for provider, options in providers:
            history_vectors.rebuild(str(self.owners), SESSION, LIVE_MODEL, provider,
                                    NATIVE_BIN if provider == "native" else None,
                                    NATIVE_WEIGHTS if provider == "native" else None)
            params = StdioServerParameters(
                command=sys.executable, cwd=str(ROOT),
                args=["-m", "moirai.history_mcp", "--config", str(self.config),
                      "--conversation-id", SESSION, "--model-dir", LIVE_MODEL, *options])

            async def run():
                async with Client(params, read_timeout_seconds=60) as client:
                    self.assertIn("history_semantic_search",
                                  {tool.name for tool in (await client.list_tools()).tools})
                    result = await client.call_tool("history_semantic_search", {
                        "conversation_id": SESSION, "query": "A cat rests on a sofa."})
                    self.assertFalse(result.is_error, str(result))
                    self.assertEqual(result.structured_content["results"][0]["message_index"], 0)
                    source = await client.call_tool("history_get_message", {
                        "conversation_id": SESSION, "message_index": 0,
                        "snapshot_sha256": result.structured_content["snapshot_sha256"]})
                    self.assertFalse(source.is_error, str(source))

            anyio.run(run)


if __name__ == "__main__":
    unittest.main()
