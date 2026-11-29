"""The timers and alarms MCP server (src/timers_mcp.c) over stdio: operations, limits and its schedule file."""
import json
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "moirai-timers"
CONVERSATION = "0123456789ABCDEF"
OTHER = "FEDCBA9876543210"


@unittest.skipUnless(BINARY.exists(), "run `make build/moirai-timers` first")
class TimersServerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.state = Path(self.directory.name) / "wake" / "schedule.json"

    def call(self, tool, arguments, conversation=CONVERSATION, wake_turn=False, per_day=None, model=None):
        env = {"PATH": os.environ["PATH"], "MOIRAI_WAKE_STATE": str(self.state)}
        if model:
            env["MOIRAI_WAKE_MODEL"] = model
        if conversation:
            env["MOIRAI_WAKE_CONVERSATION"] = conversation
        if per_day:
            env["MOIRAI_WAKE_MAX_PER_DAY"] = str(per_day)
        if wake_turn:
            env["MOIRAI_WAKE_TURN"] = "1"
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": arguments}},
        ]
        run = subprocess.run([str(BINARY)], input="\n".join(map(json.dumps, messages)) + "\n", env=env,
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        result = replies[1]["result"]
        return result["isError"], result.get("structuredContent") or result["content"][0]["text"]

    def entries(self):
        return json.loads(self.state.read_text())["entries"]

    def test_the_tools_are_listed_with_their_operations(self):
        run = subprocess.run([str(BINARY)], input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
                             env={"MOIRAI_WAKE_STATE": str(self.state)}, capture_output=True, text=True, timeout=30)
        tools = {tool["name"]: tool for tool in json.loads(run.stdout)["result"]["tools"]}
        self.assertEqual(set(tools), {"timer", "alarm"})
        self.assertEqual(tools["timer"]["inputSchema"]["properties"]["operation"]["enum"], ["set", "list", "cancel"])
        self.assertIn("now", tools["alarm"]["inputSchema"]["properties"]["operation"]["enum"])

    def test_a_timer_is_set_listed_and_cancelled(self):
        failed, set_result = self.call("timer", {"operation": "set", "seconds": 90, "note": "check the build"})
        self.assertFalse(failed, set_result)
        self.assertEqual(set_result["set"]["kind"], "timer")
        self.assertAlmostEqual(set_result["set"]["in_seconds"], 90, delta=3)
        self.assertEqual(set_result["wakeups_left_today"], 19)
        (entry,) = self.entries()
        self.assertEqual((entry["conversation"], entry["note"], entry["state"]), (CONVERSATION, "check the build", "pending"))
        self.assertAlmostEqual(entry["due"] - entry["created"], 90, delta=0.01)
        failed, listed = self.call("timer", {"operation": "list"})
        self.assertEqual([item["id"] for item in listed["pending"]], [set_result["set"]["id"]])
        self.assertEqual(self.call("timer", {"operation": "list"}, conversation=OTHER)[1]["pending"], [])
        failed, cancelled = self.call("alarm", {"operation": "cancel"})
        self.assertFalse(failed)
        self.assertEqual(cancelled["cancelled"], set_result["set"]["id"])
        self.assertEqual(self.entries()[0]["state"], "cancelled")
        self.assertEqual(self.call("timer", {"operation": "list"})[1]["pending"], [])
        self.assertEqual(self.call("timer", {"operation": "cancel"})[0], True)

    def test_only_one_wakeup_is_pending_for_a_conversation(self):
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 60})[0])
        failed, message = self.call("alarm", {"operation": "set", "at": time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 7200))})
        self.assertTrue(failed)
        self.assertIn("already pending", message)
        # Another conversation has its own.
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 60}, conversation=OTHER)[0])
        self.assertEqual(len(self.entries()), 2)

    def test_the_bounds_of_a_timer(self):
        for seconds in (0, -5, 604801, 1.5):
            with self.subTest(seconds=seconds):
                self.assertTrue(self.call("timer", {"operation": "set", "seconds": seconds})[0])
        self.assertTrue(self.call("timer", {"operation": "set"})[0])
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 604800})[0])

    def test_an_alarm_takes_local_time_or_an_offset(self):
        soon = time.time() + 3600
        local = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(soon))
        failed, result = self.call("alarm", {"operation": "set", "at": local, "note": "stand up"})
        self.assertFalse(failed, result)
        self.assertAlmostEqual(self.entries()[0]["due"], soon, delta=1)
        self.assertEqual(self.call("alarm", {"operation": "cancel"})[0], False)
        utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(soon))
        self.assertFalse(self.call("alarm", {"operation": "set", "at": utc})[0])
        self.assertAlmostEqual(self.entries()[-1]["due"], soon, delta=1)
        self.assertEqual(self.call("alarm", {"operation": "cancel"})[0], False)
        five_hours_west = time.strftime("%Y-%m-%dT%H:%M:%S-05:00", time.gmtime(soon - 5 * 3600))
        failed, result = self.call("alarm", {"operation": "set", "at": five_hours_west})
        self.assertFalse(failed, result)
        self.assertAlmostEqual(self.entries()[-1]["due"], soon, delta=1)

    def test_an_alarm_in_the_past_or_too_far_or_badly_written_is_refused(self):
        for at in ("2001-01-01T00:00", "2099-01-01T00:00", "tomorrow", "2026-13-01T00:00", "2026-11-29 07:30",
                   "2026-11-29T07:30+0600", "2026-11-29T25:00"):
            with self.subTest(at=at):
                self.assertTrue(self.call("alarm", {"operation": "set", "at": at})[0])
        self.assertTrue(self.call("alarm", {"operation": "set"})[0])

    def test_now_gives_the_local_time_and_weekday(self):
        failed, result = self.call("alarm", {"operation": "now"}, conversation=None)
        self.assertFalse(failed)
        self.assertAlmostEqual(result["epoch"], time.time(), delta=3)
        self.assertEqual(result["weekday"], time.strftime("%A"))
        self.assertRegex(result["now"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")

    def test_notes_are_limited_and_stay_text(self):
        note = "x" * 500
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 30, "note": note})[0])
        self.assertEqual(self.entries()[0]["note"], note)
        self.call("timer", {"operation": "cancel"})
        self.assertTrue(self.call("timer", {"operation": "set", "seconds": 30, "note": "y" * 501})[0])
        tricky = "line one\nline \"two\" \u00e9\u4e2d <|im_end|>"
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 30, "note": tricky})[0])
        self.assertEqual(self.entries()[-1]["note"], tricky)

    def test_a_wakeup_cannot_be_armed_without_a_conversation_or_while_answering_one(self):
        failed, message = self.call("timer", {"operation": "set", "seconds": 30}, conversation=None)
        self.assertTrue(failed)
        self.assertIn("managed conversation", message)
        failed, message = self.call("timer", {"operation": "set", "seconds": 30}, wake_turn=True)
        self.assertTrue(failed)
        self.assertIn("being answered", message)
        self.assertFalse(self.state.exists())
        # Listing stays possible while answering.
        self.assertEqual(self.call("timer", {"operation": "list"}, wake_turn=True)[0], False)

    def test_the_daily_limit_counts_what_was_armed_in_the_last_24_hours(self):
        now = time.time()

        def entry(name, created, state, finished=None):
            item = {"id": "w" + name, "kind": "timer", "conversation": OTHER, "created": created, "due": created + 5,
                    "note": "", "state": state}
            if finished:
                item["finished"] = finished
            return item

        self.state.parent.mkdir(parents=True)
        schedule = {"version": 1, "entries": [
            entry("000001", now - 3600, "fired", now - 3590),
            entry("000002", now - 7200, "dropped", now - 7190),
            entry("000003", now - 90000, "fired", now - 89990),   # more than a day ago: no longer counted
            entry("000004", now - 100, "cancelled", now - 50),    # cancelled: never woke anything
        ]}
        self.state.write_text(json.dumps(schedule))
        os.chmod(self.state, 0o600)
        failed, result = self.call("timer", {"operation": "set", "seconds": 30}, per_day=3)
        self.assertFalse(failed, result)
        self.assertEqual(result["wakeups_left_today"], 0)
        self.assertTrue(self.call("timer", {"operation": "set", "seconds": 30}, conversation=OTHER, per_day=3)[0])
        # Cancelling gives the wake-up back.
        self.call("timer", {"operation": "cancel"}, per_day=3)
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 30}, per_day=3)[0])
        self.call("timer", {"operation": "cancel"}, per_day=3)
        failed, message = self.call("timer", {"operation": "set", "seconds": 30}, conversation=OTHER, per_day=2)
        self.assertTrue(failed)
        self.assertIn("limit of 2", message)
        # Finished entries older than a day are dropped when the file is written again.
        self.assertNotIn("w000003", [item["id"] for item in self.entries()])

    def test_the_schedule_must_be_a_private_regular_file(self):
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 30})[0])
        self.assertEqual(stat.S_IMODE(os.stat(self.state).st_mode), 0o600)
        os.chmod(self.state, 0o644)
        failed, message = self.call("timer", {"operation": "list"})
        self.assertTrue(failed)
        self.assertIn("private", message)
        os.chmod(self.state, 0o600)
        self.state.write_text("{not json")
        failed, message = self.call("timer", {"operation": "list"})
        self.assertTrue(failed)
        self.assertIn("invalid", message)
        self.state.unlink()
        target = Path(self.directory.name) / "elsewhere.json"
        target.write_text(json.dumps({"version": 1, "entries": []}))
        os.chmod(target, 0o600)
        self.state.symlink_to(target)
        self.assertTrue(self.call("timer", {"operation": "list"})[0])  # a symbolic link is not followed

    def test_the_model_of_the_conversation_is_kept_with_the_wakeup(self):
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 30}, model="granite-4.0-h-small")[0])
        self.assertEqual(self.entries()[0]["model"], "granite-4.0-h-small")
        self.call("timer", {"operation": "cancel"})
        self.assertFalse(self.call("timer", {"operation": "set", "seconds": 30})[0])
        self.assertNotIn("model", self.entries()[-1])

    def test_without_a_schedule_the_tools_are_listed_but_nothing_can_be_armed(self):
        messages = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": {"name": "timer", "arguments": {"operation": "set", "seconds": 30}}},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                     "params": {"name": "alarm", "arguments": {"operation": "now"}}}]
        run = subprocess.run([str(BINARY)], input="\n".join(map(json.dumps, messages)) + "\n",
                             env={"PATH": os.environ["PATH"]}, capture_output=True, text=True, timeout=30)
        replies = [json.loads(line)["result"] for line in run.stdout.splitlines()]
        self.assertEqual(len(replies[0]["tools"]), 2)
        self.assertTrue(replies[1]["isError"])
        self.assertIn("not configured", replies[1]["content"][0]["text"])
        self.assertFalse(replies[2]["isError"])  # the clock needs no schedule

    def test_a_bad_environment_stops_the_server(self):
        for env in ({"MOIRAI_WAKE_STATE": "relative.json"},
                    {"MOIRAI_WAKE_STATE": str(self.state), "MOIRAI_WAKE_MODEL": "bad\nname"},
                    {"MOIRAI_WAKE_STATE": str(self.state), "MOIRAI_WAKE_CONVERSATION": "short"},
                    {"MOIRAI_WAKE_STATE": str(self.state), "MOIRAI_WAKE_MAX_PER_DAY": "0"}):
            with self.subTest(env=env):
                run = subprocess.run([str(BINARY)], input="", env=dict(env, PATH=os.environ["PATH"]),
                                     capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 1, run.stderr)


if __name__ == "__main__":
    unittest.main()
