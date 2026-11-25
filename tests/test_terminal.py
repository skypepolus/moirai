import json
import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai.coordinator import EngineError, Session  # noqa: E402
from moirai.ownership import SessionOwnership  # noqa: E402
from moirai.terminal import _print_reply  # noqa: E402

FAKE = str(ROOT / "tests" / "fake_moirae.py")


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sessions = self.root / "sessions"
        self.sessions.mkdir()
        self.addCleanup(self.stop_fake_sessions)
        cmd = lambda role: [sys.executable, FAKE, role]
        model = {role: cmd(role) for role in ("session_create", "backend", "shutdown")}
        model.update(input_frontend=cmd("input"), output_frontend=cmd("output"),
                     chat_template="qwen2.5-32b")
        self.model = model
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"models": {"fake": model},
                                           "session_root": str(self.sessions),
                                           "ownership_root": str(self.root / "ownership"),
                                           "ready_timeout": 5, "reply_timeout": 5}))
        self.env = dict(os.environ, FAKE_MOIRAE_ROOT=str(self.sessions))

    def stop_fake_sessions(self):
        for directory in self.sessions.iterdir():
            (directory / "stop").touch()
            (directory / "release").touch()

    def run_terminal(self, text, *args):
        return subprocess.run([sys.executable, "-m", "moirai.terminal", "--config",
                               str(self.config), *args], input=text, text=True,
                              capture_output=True, cwd=ROOT, env=self.env, timeout=15)

    def test_chat_file_and_resume_same_engine_session(self):
        source = self.root / "example code.py"
        source.write_text("def add(a, b):\n    return a + b\n")
        first = self.run_terminal('/file "%s"\n/paste\nReview this code\n'
                                  'and suggest improvements.\n.\n/quit\n' % source)
        self.assertEqual(first.returncode, 0, first.stderr)
        session_id = re.search(r"Session: ([0-9A-F]{16})", first.stdout).group(1)
        self.assertIn("assistant> echo:", first.stdout)
        directory = self.sessions / session_id
        self.assertTrue((directory / "stop").exists())
        self.assertFalse((directory / "backend.sock").exists())
        self.assertIn("def add(a, b):", (directory / "log").read_text())
        self.assertEqual((directory / "input_modes").read_text(), "raw\n")

        resumed = self.run_terminal("Does it handle zero?\n/quit\n",
                                    "--model", "fake", "--resume", session_id)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("Session: " + session_id, resumed.stdout)
        self.assertIn("assistant> echo: Does it handle zero?", resumed.stdout)
        self.assertEqual(list(self.sessions.iterdir()), [directory])
        self.assertEqual((directory / "input_modes").read_text(), "raw\nnormal\n")
        self.assertTrue((directory / "log").read_text().endswith("Does it handle zero?\n"))

    def test_memory_warning_is_visible(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _print_reply(iter([("warning", "history retrieval failed: unavailable"),
                               ("text", "answer"), ("end", "ETX")]))
        self.assertIn("[Memory warning: history retrieval failed: unavailable]", output.getvalue())
        self.assertIn("answer", output.getvalue())

    def test_managed_history_failure_continues_with_warning(self):
        config = json.loads(self.config.read_text())
        config["models"]["fake"]["chat_template"] = "granite-4.0-h-small"
        config["models"]["fake"]["history_memory"] = {
            "model_dir": str(self.root / "missing"), "provider": "native",
            "native_bin": "missing-minilm", "native_weights": "missing-minilm-weights",
        }
        self.config.write_text(json.dumps(config))
        self.env["FAKE_MOIRAE_HISTORY_TOOL"] = "1"
        result = self.run_terminal("request history\n/quit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[Memory warning: history retrieval failed:", result.stdout)
        self.assertIn("[Memory warning: history indexing failed:", result.stdout)
        self.assertIn("remembered answer", result.stdout)

    def test_invalid_or_active_session_is_not_started_or_shutdown(self):
        invalid = self.run_terminal("", "--model", "fake", "--resume", "../bad")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("16 hexadecimal", invalid.stderr)

        session = self.sessions / "0000000000000001"
        session.mkdir()
        owner = SessionOwnership(str(self.root / "ownership"), session.name, "fake", self.model,
                                 str(self.sessions), new=True)
        owner.save("clean", 0)
        owner.close()
        (session / "backend.sock").touch()
        active = self.run_terminal("", "--model", "fake", "--resume", session.name)
        self.assertNotEqual(active.returncode, 0)
        self.assertIn("active or stale sockets", active.stderr)
        self.assertTrue((session / "backend.sock").exists())
        self.assertFalse((session / "stop").exists())

    def test_resume_start_failure_does_not_send_shutdown_to_existing_session(self):
        session = self.sessions / "0000000000000001"
        session.mkdir()
        owner = SessionOwnership(str(self.root / "ownership"), session.name, "fake", {},
                                 str(self.sessions), new=True)
        owner.save("clean", 0)
        owner.close()
        with mock.patch.object(Session, "_start", side_effect=EngineError("startup failed")), \
                mock.patch("moirai.coordinator.subprocess.run") as run:
            with self.assertRaisesRegex(EngineError, "startup failed"):
                Session("fake", {}, str(self.sessions), 1, session_id=session.name,
                        ownership_root=str(self.root / "ownership"))
        run.assert_not_called()

    def test_shutdown_failure_is_reported_as_failure(self):
        self.env["FAKE_MOIRAE_SHUTDOWN_FAIL"] = "1"
        result = self.run_terminal("hello\n/quit\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("simulated shutdown failure", result.stderr)
        self.assertIn("inspect before resuming", result.stderr)
        session_id = re.search(r"Session: ([0-9A-F]{16})", result.stdout).group(1)
        record = json.loads((self.root / "ownership" / session_id / "session.json").read_text())
        self.assertEqual(record["status"], "active")

    def test_switch_back_reuses_matching_engine_session(self):
        config = json.loads(self.config.read_text())
        config["models"]["other"] = self.model
        self.config.write_text(json.dumps(config))
        result = self.run_terminal("first\n/model other\n/model fake\n/title My chat\nsecond\n/quit\n",
                                   "--model", "fake")
        self.assertEqual(result.returncode, 0, result.stderr)
        sid = re.search(r"Session: ([0-9A-F]{16})", result.stdout).group(1)
        conversation = json.loads((self.root / "ownership" / sid / "conversation.json").read_text())
        self.assertEqual(conversation["title"], "My chat")
        self.assertEqual(len(conversation["links"]), 2)
        self.assertEqual((self.sessions / sid / "input_modes").read_text(), "raw\nnormal\n")
        self.assertEqual(conversation["links"][0]["revision"], len(conversation["messages"]))
        self.assertIsNone(conversation["links"][1]["revision"])

    def test_sigterm_stops_session(self):
        proc = subprocess.Popen([sys.executable, "-m", "moirai.terminal", "--config",
                                 str(self.config)], cwd=ROOT, env=self.env, text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        try:
            first = proc.stdout.readline()
            session_id = re.search(r"Session: ([0-9A-F]{16})", first).group(1)
            proc.send_signal(signal.SIGTERM)
            _, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 130, stderr)
            self.assertTrue((self.sessions / session_id / "stop").exists())
            self.assertFalse((self.sessions / session_id / "backend.sock").exists())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
