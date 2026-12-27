"""The client's own tools (moirai/client_tools.py): confinement to the workspace, limits and edits."""
import os
import tempfile
import unittest
from pathlib import Path

from moirai import client_tools
from moirai.client_tools import Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name).resolve()
        self.root = base / "work"
        (self.root / "src").mkdir(parents=True)
        (self.root / "src" / "a.py").write_text("one\ntwo\nthree\nfour\n")
        (self.root / "src" / "b.txt").write_text("needle here\n")
        (base / "secret.txt").write_text("outside")
        self.outside = base / "secret.txt"
        self.workspace = Workspace(self.root)

    def test_files_outside_the_workspace_are_out_of_reach(self):
        for path in ("../secret.txt", str(self.outside)):
            self.assertIn("outside the workspace", self.workspace.call("read_file", {"path": path}))
        os.symlink(self.outside, self.root / "link.txt")
        self.assertIn("outside the workspace", self.workspace.call("read_file", {"path": "link.txt"}))
        self.assertIn("outside the workspace", self.workspace.call("edit_file", {
            "path": "link.txt", "old_text": "outside", "new_text": "changed"}))
        self.assertEqual(self.outside.read_text(), "outside")
        self.assertIn("outside the workspace", self.workspace.call("search", {"pattern": "x", "path": ".."}))

    def test_reading_by_lines(self):
        self.assertEqual(self.workspace.call("read_file", {"path": "src/a.py", "start_line": 2, "end_line": 3}),
                         "[src/a.py: lines 2-3 of 4]\ntwo\nthree")
        self.assertIn("past the end", self.workspace.call("read_file", {"path": "src/a.py", "start_line": 9}))
        self.assertIn("positive integer", self.workspace.call("read_file", {"path": "src/a.py", "start_line": 0}))

    def test_a_long_file_is_read_in_parts(self):
        (self.root / "long.txt").write_text("".join("%06d line\n" % n for n in range(20000)))
        first = self.workspace.call("read_file", {"path": "long.txt"})
        self.assertIn("read on with start_line=", first)
        self.assertLess(len(first), client_tools.MAX_READ_BYTES + 200)

    def test_a_binary_file_is_not_read(self):
        (self.root / "bin").write_bytes(b"\0\1\2")
        self.assertIn("binary", self.workspace.call("read_file", {"path": "bin"}))

    def test_search_finds_matches_and_lists_files(self):
        (self.root / ".git").mkdir()
        (self.root / ".git" / "x.txt").write_text("needle in git")
        self.assertEqual(self.workspace.call("search", {"pattern": "needle"}), "src/b.txt:1: needle here")
        self.assertEqual(self.workspace.call("search", {"pattern": "", "glob": "*.py"}), "src/a.py")
        self.assertIn("no match", self.workspace.call("search", {"pattern": "absent"}))
        self.assertIn("not a regular expression", self.workspace.call("search", {"pattern": "("}))
        self.assertIn("pattern='' with glob='*.md'",
                      client_tools.SCHEMAS["search"]["description"])
        for directory in (".venv", ".venv-vector", ".venv-1", "build"):
            path = self.root / directory
            path.mkdir(exist_ok=True)
            (path / "generated.md").write_text("generated\n")
        (self.root / "docs.md").write_text("real documentation\n")
        self.assertEqual(self.workspace.call("search", {
            "pattern": "", "glob": "*.md"}), "docs.md")

    def test_search_stops_at_its_limit(self):
        (self.root / "many.txt").write_text("hit\n" * 500)
        lines = self.workspace.call("search", {"pattern": "hit"}).splitlines()
        self.assertEqual(len(lines), client_tools.MAX_MATCHES + 1)
        self.assertIn("stopped", lines[-1])

    def test_an_edit_replaces_one_exact_piece_of_text(self):
        self.assertEqual(self.workspace.call("edit_file", {"path": "src/a.py", "old_text": "two\n", "new_text": "2\n"}),
                         "edited src/a.py")
        self.assertEqual((self.root / "src" / "a.py").read_text(), "one\n2\nthree\nfour\n")
        (self.root / "dup.txt").write_text("x x")
        self.assertIn("2 times", self.workspace.call("edit_file", {"path": "dup.txt", "old_text": "x", "new_text": "y"}))
        self.assertIn("not in", self.workspace.call("edit_file", {"path": "dup.txt", "old_text": "z", "new_text": "y"}))
        self.assertEqual((self.root / "dup.txt").read_text(), "x x")

    def test_edit_file_advertises_the_call_limit_before_its_use(self):
        definition = next(tool["function"] for tool in self.workspace.tools()
                          if tool["function"]["name"] == "edit_file")
        self.assertTrue(definition["description"].startswith(
            "LIMIT: tool-call bodies in one reply total at most 16 KiB UTF-8."))
        self.assertIn("continue in later tool rounds", definition["description"])
        self.assertIn("never retry an unchanged oversized payload", definition["description"])

    def test_an_edit_can_create_a_file_but_not_overwrite_one(self):
        self.assertEqual(self.workspace.call("edit_file", {"path": "new/dir/f.py", "old_text": "", "new_text": "print(1)\n"}),
                         "created new/dir/f.py")
        self.assertEqual((self.root / "new" / "dir" / "f.py").read_text(), "print(1)\n")
        self.assertIn("exists", self.workspace.call("edit_file", {"path": "new/dir/f.py", "old_text": "", "new_text": "x"}))

    def test_a_large_new_file_can_be_built_with_a_continuation_marker(self):
        path = "new/chunked.py"
        marker = "__MOIRAI_CONTINUE__"
        self.assertEqual(self.workspace.call("edit_file", {
            "path": path, "old_text": "", "new_text": "first\n" + marker}), "created " + path)
        self.assertEqual(self.workspace.call("edit_file", {
            "path": path, "old_text": marker, "new_text": "second\n" + marker}), "edited " + path)
        self.assertEqual(self.workspace.call("edit_file", {
            "path": path, "old_text": marker, "new_text": "third\n"}), "edited " + path)
        self.assertEqual((self.root / path).read_text(), "first\nsecond\nthird\n")

    def test_the_approval_shows_the_change(self):
        summary, diff = self.workspace.describe("edit_file", {"path": "src/a.py", "old_text": "two", "new_text": "2"})
        self.assertEqual(summary, "edit src/a.py")
        self.assertIn("-two", diff)
        self.assertIn("+2", diff)
        self.assertEqual(self.workspace.describe("run_command", {"command": "ls"}), ("run: ls", ""))
        self.assertIn("will fail", self.workspace.describe("edit_file", {"path": "nope", "old_text": "a", "new_text": "b"})[0])

    def test_a_command_runs_in_the_workspace_and_is_stopped_at_its_timeout(self):
        self.assertEqual(self.workspace.call("run_command", {"command": "pwd; echo err >&2; exit 3"}),
                         "exit code 3\n%s\nerr\n" % self.root)
        self.assertIn("timed out after 1 s", self.workspace.call("run_command", {"command": "sleep 30", "timeout": 1}))
        self.assertIn("exit code 0", self.workspace.call(
            "run_command", {"command": "true", "timeout": 1800}))
        self.assertIn("1 to 1800", self.workspace.call(
            "run_command", {"command": "true", "timeout": 1801}))
        definition = next(tool["function"] for tool in self.workspace.tools()
                          if tool["function"]["name"] == "run_command")
        self.assertIn("at most 1800", definition["parameters"]["properties"]["timeout"]["description"])

    def test_a_command_with_a_lot_of_output_is_clipped(self):
        result = self.workspace.call("run_command", {"command": "head -c 200000 /dev/zero | tr '\\0' x"})
        self.assertLess(len(result), client_tools.MAX_OUTPUT_BYTES + 100)
        self.assertIn("bytes left out", result)

    def test_a_read_only_workspace_offers_and_runs_only_the_reading_tools(self):
        reading = Workspace(self.root, read_only=True)
        self.assertEqual([tool["function"]["name"] for tool in reading.tools()], ["read_file", "search", "memory_status"])
        self.assertIn("no tool run_command", reading.call("run_command", {"command": "true"}))

    def test_suspend_is_checked_and_shown_to_the_user_and_the_memory_comes_from_the_client(self):
        self.assertIn("suspend must be true or false",
                      self.workspace.call("run_command", {"command": "true", "suspend": "yes"}))
        self.assertEqual(self.workspace.call("run_command", {"command": "true", "suspend": True}), "exit code 0\n")
        self.assertIn("asks to suspend", self.workspace.describe("run_command", {"command": "make", "suspend": True})[0])
        self.assertIn("not available", self.workspace.call("memory_status", {}))
        self.workspace.memory = lambda: "gateway memory: 9% free (warning)"
        self.assertEqual(self.workspace.call("memory_status", {}), "gateway memory: 9% free (warning)")

    def test_bad_calls_are_results_not_exceptions(self):
        self.assertIn("no tool frob", self.workspace.call("frob", {}))
        self.assertIn("unknown argument", self.workspace.call("read_file", {"path": "src/a.py", "mode": "x"}))
        self.assertIn("wrong arguments", self.workspace.call("read_file", {}))
        self.assertIn("JSON object", self.workspace.call("read_file", ["src/a.py"]))
        self.assertIsNone(client_tools.parse_arguments("[1]"))
        self.assertIsNone(client_tools.parse_arguments("{bad"))
        self.assertEqual(client_tools.parse_arguments(""), {})


if __name__ == "__main__":
    unittest.main()
