"""Engine session directories are collected: by the gateway, and by --gc-sessions."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request

from tests.test_parity import C_GATEWAY, GatewayFixture


def entries(directory):
    return sorted(path.name for path in Path(directory).iterdir())


def ask(fixture, content, **extra):
    payload = {"model": "granite", "messages": [{"role": "user", "content": content}]}
    payload.update(extra)
    result = fixture.run(payload)
    assert result["status"] == 200, result
    return result


class GatewayCollectsItsSessions(unittest.TestCase):
    def sessions(self, fixture):
        return entries(fixture.root / "sessions")

    def test_a_session_is_removed_when_the_gateway_stops(self):
        fixture = GatewayFixture("c", {})
        try:
            ask(fixture, "hello")
            self.assertEqual(len(self.sessions(fixture)), 1)
            fixture.process.terminate()
            fixture.process.wait(timeout=30)
            self.assertEqual(self.sessions(fixture), [])
        finally:
            fixture.close()

    def test_a_replaced_session_is_removed(self):
        fixture = GatewayFixture("c", {})
        try:
            ask(fixture, "first conversation")
            first = self.sessions(fixture)
            ask(fixture, "an unrelated conversation")
            second = self.sessions(fixture)
            self.assertEqual(len(first), 1)
            self.assertEqual(len(second), 1)
            self.assertNotEqual(first, second)
        finally:
            fixture.close()

    def test_a_failed_turn_leaves_nothing_behind(self):
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_REPLY_FAIL": "1"})
        try:
            failed = fixture.run({"model": "granite",
                                  "messages": [{"role": "user", "content": "hello"}]})
            self.assertEqual(failed["status"], 502)
            self.assertEqual(self.sessions(fixture), [])
        finally:
            fixture.close()

    def test_keep_variable_leaves_sessions_for_inspection(self):
        fixture = GatewayFixture("c", {"MOIRAI_KEEP_ENGINE_SESSIONS": "1"})
        try:
            ask(fixture, "first conversation")
            ask(fixture, "an unrelated conversation")
            self.assertEqual(len(self.sessions(fixture)), 2)
        finally:
            fixture.close()

    def test_a_session_linked_by_a_conversation_is_kept(self):
        fixture = GatewayFixture("c", {})
        try:
            result = ask(fixture, "remember this", moirai_session_id="new")
            conversation = result["body"]["moirai_session_id"]
            [engine] = self.sessions(fixture)
            record = fixture.root / "ownership" / conversation / "conversation.json"
            value = json.loads(record.read_text())
            value["links"] = [{"id": engine}]
            record.write_text(json.dumps(value))
            release = urllib.request.Request(
                "%s/v1/moirai/sessions/%s/release" % (fixture.url, conversation), b"", method="POST")
            urllib.request.urlopen(release, timeout=30).close()
            self.assertEqual(self.sessions(fixture), [engine])
        finally:
            fixture.close()


@unittest.skipUnless(C_GATEWAY.exists(), "C gateway is not built")
class SweepTests(unittest.TestCase):
    def setUp(self):
        # Unix socket paths are short on macOS, so the tree lives directly under /tmp.
        self.base = Path(tempfile.mkdtemp(prefix="mgc-", dir="/tmp"))
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)
        self.engine = self.base / "e"
        self.ownership = self.base / "o"
        self.engine.mkdir()
        self.ownership.mkdir()
        self.config = self.base / "config.json"
        self.config.write_text(json.dumps({
            "models": {"m": {"session_create": ["x"], "backend": ["x"], "input_frontend": ["x"],
                             "output_frontend": ["x"]}},
            "session_root": str(self.engine), "ownership_root": str(self.ownership)}))
        self.holders = []

    def tearDown(self):
        for holder in self.holders:
            holder.close()

    def session(self, number, age_days=30):
        name = "%016X" % number
        directory = self.engine / name
        directory.mkdir()
        for file in ("context.meta", "history.tokens", "backend.lock"):
            (directory / file).write_bytes(b"x")
        then = time.time() - age_days * 86400
        for path in [directory, *directory.iterdir()]:
            os.utime(path, (then, then))
        return name

    def conversation(self, number, links):
        name = "%016X" % number
        directory = self.ownership / name
        directory.mkdir()
        (directory / "conversation.json").write_text(json.dumps({"links": [{"id": i} for i in links]}))

    def sweep(self, *args):
        process = subprocess.run([str(C_GATEWAY), "--config", str(self.config), "--gc-sessions", *args],
                                 capture_output=True, text=True, timeout=60)
        return process

    def report(self, *args):
        process = self.sweep(*args)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_report_lists_only_unreferenced_old_idle_sessions(self):
        linked, old, new = self.session(1), self.session(2), self.session(3, age_days=0)
        self.conversation(9, [linked])
        report = self.report()
        self.assertEqual(report["collectable"], [old])
        self.assertEqual(report["referenced"], 1)
        self.assertEqual(report["too_new"], 1)
        self.assertEqual(entries(self.engine), [linked, old, new])  # a report removes nothing

    def test_delete_removes_them_and_keeps_the_rest(self):
        linked, old, new = self.session(1), self.session(2), self.session(3, age_days=0)
        self.conversation(9, [linked])
        report = self.report("--delete")
        self.assertEqual(report["removed"], [old])
        self.assertEqual(entries(self.engine), [linked, new])

    def test_min_age_zero_collects_new_sessions_too(self):
        new = self.session(3, age_days=0)
        self.assertEqual(self.report("--min-age-days", "0")["collectable"], [new])

    def test_a_session_with_a_running_backend_is_left_alone(self):
        busy, idle = self.session(1), self.session(2)
        holder = open(self.engine / busy / "backend.lock", "r+")
        self.holders.append(holder)
        fcntl.flock(holder, fcntl.LOCK_EX)
        report = self.report("--delete")
        self.assertEqual((report["removed"], report["busy"]), ([idle], [busy]))
        self.assertTrue((self.engine / busy).exists())

    def test_a_listening_socket_keeps_the_session_but_a_stale_one_does_not(self):
        live, stale = self.session(1), self.session(2)
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(self.engine / live / "output.sock"))
        listener.listen(1)
        self.holders.append(listener)
        leftover = socket.socket(socket.AF_UNIX)
        leftover.bind(str(self.engine / stale / "backend.sock"))
        leftover.close()  # the file stays behind, as after a crash
        report = self.report("--delete", "--min-age-days", "0")  # binding made both sessions new
        self.assertEqual((report["removed"], report["busy"]), ([stale], [live]))

    def test_an_unreadable_conversation_stops_the_sweep_before_anything_is_removed(self):
        old = self.session(1)
        broken = self.ownership / ("%016X" % 9)
        broken.mkdir()
        (broken / "conversation.json").write_text("{not json")
        process = self.sweep("--delete")
        self.assertEqual(process.returncode, 1)
        self.assertIn("unreadable", process.stderr)
        self.assertEqual(entries(self.engine), [old])

    def test_an_interrupted_removal_is_finished(self):
        leftover = self.engine / (".moirai-gc-%016X" % 5)
        leftover.mkdir()
        (leftover / "history.tokens").write_bytes(b"x")
        self.assertEqual(self.report()["collectable"], ["%016X" % 5])
        self.report("--delete")
        self.assertEqual(entries(self.engine), [])

    def test_other_ownership_roots_protect_their_sessions(self):
        mine, theirs = self.session(1), self.session(2)
        other = self.base / "other"
        other.mkdir()
        (other / ("%016X" % 8)).mkdir()
        (other / ("%016X" % 8) / "conversation.json").write_text(json.dumps({"links": [{"id": theirs}]}))
        report = self.report("--other-ownership-root", str(other))
        self.assertEqual(report["collectable"], [mine])


if __name__ == "__main__":
    unittest.main()
