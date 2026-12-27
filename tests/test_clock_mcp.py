"""The clock MCP server (src/clock_mcp.c) over stdio."""
import json
import os
import subprocess
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "moirai-clock"


@unittest.skipUnless(BINARY.exists(), "run `make build/moirai-clock` first")
class ClockServerTests(unittest.TestCase):
    def call(self, arguments, tz=None):
        env = {"PATH": os.environ["PATH"]}
        if tz:
            env["TZ"] = tz
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "clock", "arguments": arguments}},
        ]
        run = subprocess.run([str(BINARY)], input="\n".join(map(json.dumps, messages)) + "\n", env=env,
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout.splitlines()[1])["result"]
        return result["isError"], result.get("structuredContent") or result["content"][0]["text"]

    def test_the_tool_is_listed_as_read_only(self):
        run = subprocess.run([str(BINARY)], input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
                             capture_output=True, text=True, timeout=30)
        (tool,) = json.loads(run.stdout)["result"]["tools"]
        self.assertEqual(tool["name"], "clock")
        self.assertTrue(tool["annotations"]["readOnlyHint"])
        self.assertEqual(tool["inputSchema"]["properties"]["operation"]["enum"], ["now", "convert"])

    def test_now_is_the_local_time_by_default(self):
        failed, result = self.call({"operation": "now"}, tz="America/Chicago")
        self.assertFalse(failed)
        self.assertAlmostEqual(result["epoch"], time.time(), delta=3)
        now = result["now"]
        self.assertEqual((now["zone"], now["abbreviation"]), ("local", now["abbreviation"]))
        self.assertIn(now["abbreviation"], ("CST", "CDT"))
        self.assertRegex(now["time"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d-0[56]:00$")

    def test_now_in_a_named_zone(self):
        failed, result = self.call({"operation": "now", "timezone": "Asia/Seoul"}, tz="America/Chicago")
        self.assertFalse(failed)
        self.assertTrue(result["now"]["time"].endswith("+09:00"))
        self.assertEqual((result["now"]["zone"], result["now"]["abbreviation"]), ("Asia/Seoul", "KST"))
        failed, result = self.call({"operation": "now", "timezone": "UTC"})
        self.assertTrue(result["now"]["time"].endswith("+00:00"))
        self.assertEqual(self.call({"operation": "now", "timezone": "local"}, tz="Asia/Seoul")[1]["now"]["time"][-6:],
                         "+09:00")

    def test_convert_between_zones(self):
        failed, result = self.call({"operation": "convert", "time": "2026-07-04T09:30", "from": "America/Chicago",
                                    "to": "Asia/Seoul"})
        self.assertFalse(failed, result)
        self.assertEqual(result["from"]["time"], "2026-07-04T09:30:00-05:00")
        self.assertEqual(result["to"]["time"], "2026-07-04T23:30:00+09:00")
        self.assertEqual((result["from"]["weekday"], result["to"]["weekday"]), ("Saturday", "Saturday"))
        # An offset in the time wins over the zone it is said to be in; winter time in Chicago is an hour less.
        failed, result = self.call({"operation": "convert", "time": "2026-01-15T00:00:00Z", "to": "America/Chicago"})
        self.assertEqual(result["to"]["time"], "2026-01-14T18:00:00-06:00")
        self.assertEqual(result["to"]["weekday"], "Wednesday")
        # A date that crosses midnight.
        failed, result = self.call({"operation": "convert", "time": "2026-11-29T23:00", "from": "UTC",
                                    "to": "Asia/Seoul"})
        self.assertEqual(result["to"]["time"], "2026-11-30T08:00:00+09:00")

    def test_what_is_not_a_zone_or_a_time_is_refused(self):
        for arguments in ({"operation": "now", "timezone": "Mars/Olympus"}, {"operation": "now", "timezone": "../etc/passwd"},
                          {"operation": "now", "timezone": "/etc/passwd"}, {"operation": "now", "timezone": "EST5EDT4"},
                          {"operation": "now", "timezone": ""}, {"operation": "now", "timezone": "Asia//Seoul"},
                          {"operation": "convert", "time": "noon", "to": "UTC"},
                          {"operation": "convert", "time": "2026-11-29T07:30"}, {"operation": "convert", "to": "UTC"},
                          {"operation": "convert", "time": "2026-11-29T07:30", "to": "Nowhere/Land"},
                          {"operation": "later"}, {"operation": "now", "surprise": "x"}, {}):
            with self.subTest(arguments=arguments):
                self.assertTrue(self.call(arguments)[0])

    def test_the_zone_of_one_call_does_not_leak_into_the_next(self):
        messages = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}] + [
            {"jsonrpc": "2.0", "id": 2 + number, "method": "tools/call",
             "params": {"name": "clock", "arguments": arguments}}
            for number, arguments in enumerate(({"operation": "now", "timezone": "Asia/Seoul"}, {"operation": "now"}))]
        run = subprocess.run([str(BINARY)], input="\n".join(map(json.dumps, messages)) + "\n",
                             env={"PATH": os.environ["PATH"], "TZ": "America/Chicago"}, capture_output=True,
                             text=True, timeout=30)
        replies = [json.loads(line)["result"].get("structuredContent") for line in run.stdout.splitlines()][1:]
        self.assertTrue(replies[0]["now"]["time"].endswith("+09:00"))
        self.assertRegex(replies[1]["now"]["time"], r"-0[56]:00$")


if __name__ == "__main__":
    unittest.main()
