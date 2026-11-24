import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from moirai import history
from moirai.conversation import Conversation
from moirai.ownership import OwnershipError


ROOT = Path(__file__).resolve().parents[1]
SESSION = "1234567890ABCDEF"


class HistoryTests(unittest.TestCase):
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
            {"role": "user", "content": "The cobalt lantern is in the attic."},
            {"role": "assistant", "content": "I will remember the cobalt lantern."},
            {"role": "user", "content": "The red umbrella is downstairs."},
        ]
        conversation.begin("secret unfinished turn", True)
        conversation.close()
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"ownership_root": str(self.owners)}))

    def test_explicit_search_returns_references_and_excludes_pending(self):
        before = (self.directory / "conversation.json").read_bytes()
        report = history.rebuild(str(self.owners), SESSION.lower())
        self.assertEqual(report["indexed_messages"], 3)
        results = sorted(history.search(str(self.owners), SESSION, "cobalt")["results"],
                         key=lambda result: result["message_index"])
        self.assertEqual([result["message_index"] for result in results], [0, 1])
        self.assertEqual([result["role"] for result in results], ["user", "assistant"])
        self.assertTrue(all("cobalt" in result["excerpt"] for result in results))
        self.assertEqual(history.search(str(self.owners), SESSION, "unfinished")["results"], [])
        self.assertEqual((self.directory / "conversation.json").read_bytes(), before)
        self.assertEqual(os.stat(self.directory / history.INDEX_NAME).st_mode & 0o777, 0o600)

    def test_changed_history_requires_rebuild_and_removes_old_results(self):
        history.rebuild(str(self.owners), SESSION)
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        conversation.data["messages"][0]["content"] = "A silver compass."
        conversation.data["messages"].pop(1)
        conversation.save()
        conversation.close()
        with self.assertRaisesRegex(OwnershipError, "stale"):
            history.search(str(self.owners), SESSION, "cobalt")
        history.rebuild(str(self.owners), SESSION)
        self.assertEqual(history.search(str(self.owners), SESSION, "cobalt")["results"], [])
        self.assertEqual(history.search(str(self.owners), SESSION, "compass")["results"][0]
                         ["message_index"], 0)

    def test_failed_or_racing_rebuild_preserves_existing_index(self):
        history.rebuild(str(self.owners), SESSION)
        index = self.directory / history.INDEX_NAME
        before = index.read_bytes()
        original = history._snapshot
        with mock.patch.object(history, "_snapshot", side_effect=[
                original(str(self.directory), SESSION), ([], "changed")]):
            with self.assertRaisesRegex(OwnershipError, "changed during indexing"):
                history.rebuild(str(self.owners), SESSION)
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual(list(self.directory.glob(".history-*.sqlite3")), [])

    def test_private_index_and_missing_index_are_enforced(self):
        with self.assertRaisesRegex(OwnershipError, "missing"):
            history.search(str(self.owners), SESSION, "cobalt")
        history.rebuild(str(self.owners), SESSION)
        index = self.directory / history.INDEX_NAME
        index.chmod(0o644)
        with self.assertRaisesRegex(OwnershipError, "private"):
            history.search(str(self.owners), SESSION, "cobalt")
        index.unlink()
        index.symlink_to(self.directory / "conversation.json")
        with self.assertRaises(OSError):
            history.search(str(self.owners), SESSION, "cobalt")

    def test_corrupt_index_can_be_rebuilt(self):
        history.rebuild(str(self.owners), SESSION)
        index = self.directory / history.INDEX_NAME
        index.write_bytes(b"not a database")
        with self.assertRaises(sqlite3.DatabaseError):
            history.search(str(self.owners), SESSION, "cobalt")
        history.rebuild(str(self.owners), SESSION)
        self.assertEqual(len(history.search(str(self.owners), SESSION, "cobalt")["results"]), 2)

    def test_search_rejects_concurrent_changes(self):
        history.rebuild(str(self.owners), SESSION)
        snapshot = history._snapshot(str(self.directory), SESSION)
        with mock.patch.object(history, "_snapshot", side_effect=[snapshot, ([], "changed")]):
            with self.assertRaisesRegex(OwnershipError, "changed during search"):
                history.search(str(self.owners), SESSION, "cobalt")

    def test_limits_and_invalid_query_fail_explicitly(self):
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        conversation.data["messages"].append({"role": "user", "content": "cobalt" * 150})
        conversation.save()
        conversation.close()
        history.rebuild(str(self.owners), SESSION)
        self.assertEqual(len(history.search(str(self.owners), SESSION, "cobalt", 1)["results"]), 1)
        excerpt = history.search(str(self.owners), SESSION, "cobalt" * 150)["results"][0]["excerpt"]
        self.assertEqual(len(excerpt), history.MAX_EXCERPT)
        for limit in (0, 51):
            with self.assertRaises(OwnershipError):
                history.search(str(self.owners), SESSION, "cobalt", limit)
        with self.assertRaises(sqlite3.Error):
            history.search(str(self.owners), SESSION, '"unterminated')

    def test_search_while_conversation_is_owned(self):
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        try:
            history.rebuild(str(self.owners), SESSION)
            self.assertEqual(len(history.search(str(self.owners), SESSION, "cobalt")["results"]), 2)
        finally:
            conversation.close()

    def test_cli_build_search_and_error(self):
        def run(*args):
            return subprocess.run([sys.executable, "-m", "moirai.history", "--config",
                                   str(self.config), *args], cwd=ROOT, capture_output=True,
                                  text=True, timeout=10)
        result = run("rebuild", SESSION)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = run("search", SESSION, '"red umbrella"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["results"][0]["message_index"], 2)
        result = run("search", SESSION, '"unterminated')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("moirai history:", result.stderr)


if __name__ == "__main__":
    unittest.main()
