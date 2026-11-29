"""Both gateways publish a model's tool calls on GET /v1/moirai/events, with the same events."""
import http.client
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.test_parity import GatewayFixture

ROOT = Path(__file__).resolve().parents[1]


class Stream:
    """A client of GET /v1/moirai/events that keeps what it receives."""

    def __init__(self, port, query=""):
        self.events = []
        self.changed = threading.Condition()
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        self.connection.request("GET", "/v1/moirai/events" + query)
        self.response = self.connection.getresponse()
        self.status = self.response.status
        if self.status == 200:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        name = data = None
        try:
            for raw in self.response:
                line = raw.decode().rstrip("\n")
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                elif not line and data is not None:
                    with self.changed:
                        self.events.append((name, data))
                        self.changed.notify_all()
                    name = data = None
        except (OSError, ValueError, http.client.HTTPException):
            pass

    def wait_for(self, count, seconds=20):
        deadline = time.time() + seconds
        with self.changed:
            while len(self.events) < count:
                left = deadline - time.time()
                if left <= 0:
                    break
                self.changed.wait(left)
            return list(self.events)

    def close(self):
        self.connection.close()


def shape(event):
    """An event without what differs between runs and gateways: the sequence, the clock, the conversation, the time taken."""
    kept = {key: value for key, value in event.items() if key not in ("sequence", "time", "conversation", "seconds")}
    return kept


@unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP dependencies required")
class ToolEventTests(unittest.TestCase):
    def run_both(self, env, tools=("echo",), session="new", message="use echo", stream_query=""):
        outcomes = []
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, env, mcp=True, mcp_tools=tools)
            stream = Stream(fixture.port, stream_query)
            try:
                self.assertEqual(stream.status, 200, implementation)
                result = fixture.run({"model": "granite", "moirai_session_id": session,
                                      "messages": [{"role": "user", "content": message}]})
                self.assertEqual(result["status"], 200, (implementation, result))
                events = stream.wait_for(2)
                outcomes.append((events, result["body"]["moirai_session_id"]))
            finally:
                stream.close()
                fixture.close()
        return outcomes

    def test_a_tool_call_and_its_result_are_published(self):
        (python, python_id), (native, native_id) = self.run_both({"FAKE_MOIRAE_MCP_TOOL": "1"})
        for events, session_id in ((python, python_id), (native, native_id)):
            self.assertEqual([name for name, _ in events], ["tool_call", "tool_result"])
            call, result = events[0][1], events[1][1]
            self.assertEqual((call["type"], result["type"]), ("tool_call", "tool_result"))
            self.assertEqual(call["call"], result["call"])
            self.assertEqual((call["conversation"], result["conversation"]), (session_id, session_id))
            self.assertEqual((call["model"], call["tool"]), ("granite", "local/echo"))
            self.assertEqual(json.loads(call["arguments"]), {"text": "hello"})
            self.assertTrue(result["ok"])
            self.assertIn("hello", result["result"])
            self.assertGreaterEqual(result["seconds"], 0)
            self.assertLess(events[0][1]["sequence"], events[1][1]["sequence"])
        self.assertEqual([shape(e) for _, e in python], [shape(e) for _, e in native])

    def test_a_tool_that_reports_an_error_is_not_ok(self):
        outcomes = self.run_both({"FAKE_MOIRAE_MCP_TOOL": "1", "FAKE_MOIRAE_MCP_NAME": "local/failure"},
                                 tools=("echo", "failure"))
        for events, _ in outcomes:
            self.assertFalse(events[1][1]["ok"])
            self.assertEqual(events[0][1]["tool"], "local/failure")
        self.assertEqual([shape(e) for _, e in outcomes[0][0]], [shape(e) for _, e in outcomes[1][0]])

    def test_long_text_is_cut_the_same_way(self):
        text = "é" * 1500    # 3,000 bytes: more than an event carries
        outcomes = self.run_both({"FAKE_MOIRAE_MCP_TOOL": "1", "FAKE_MOIRAE_MCP_ARGS": json.dumps({"text": text})})
        for events, _ in outcomes:
            call = events[0][1]
            self.assertTrue(call["truncated"])
            self.assertLessEqual(len(call["arguments"].encode()), 2000)
            self.assertNotIn("\ufffd", call["arguments"])
        self.assertEqual(outcomes[0][0][0][1]["arguments"], outcomes[1][0][0][1]["arguments"])

    def test_the_dashboard_follows_a_running_gateway(self):
        dashboard = ROOT.parent / "ananke" / "tools" / "ananke_dash.py"
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_MCP_TOOL": "1"}, mcp=True)
            home = tempfile.TemporaryDirectory()
            follower = subprocess.Popen(
                [sys.executable, str(dashboard), "--home", home.name, "tools", "default", "--url", fixture.url,
                 "--count", "2"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertIn("following", follower.stderr.readline(), implementation)   # connected before the call
                result = fixture.run({"model": "granite", "moirai_session_id": "new",
                                      "messages": [{"role": "user", "content": "use echo"}]})
                self.assertEqual(result["status"], 200, result)
                out, _ = follower.communicate(timeout=30)
                lines = out.splitlines()
                self.assertEqual(len(lines), 2, (implementation, out))
                self.assertRegex(lines[0], r"^\d\d:\d\d:\d\d > #\d+ local/echo \{\"text\":\"hello\"\}$")
                self.assertRegex(lines[1], r"^\d\d:\d\d:\d\d ok   #\d+ local/echo \d+\.\d\ds .*hello")
                self.assertEqual(follower.returncode, 0)
            finally:
                if follower.poll() is None:
                    follower.kill()
                    follower.communicate()
                home.cleanup()
                fixture.close()

    def test_the_dashboard_finds_the_gateway_by_its_port(self):
        sys.path.insert(0, str(ROOT.parent / "ananke" / "tools"))
        from dashboard import tools
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {})
            try:
                from dashboard import procs
                tree = {"moirae": ROOT / "none", "moirai": ROOT / "none"}
                with mock.patch.object(procs, "_environment", return_value={}):
                    found = [g for g in tools.gateways("default", tree) if g["port"] == fixture.port]
                self.assertEqual([g["url"] for g in found], [fixture.url], implementation)
            finally:
                fixture.close()

    def test_a_stream_can_follow_one_conversation(self):
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_MCP_TOOL": "1"}, mcp=True)
        other = Stream(fixture.port, "?conversation=0000000000000001")
        try:
            self.assertEqual(other.status, 200)
            self.assertEqual(Stream(fixture.port, "?conversation=bad").status, 400)
            fixture.run({"model": "granite", "moirai_session_id": "new",
                         "messages": [{"role": "user", "content": "use echo"}]})
            self.assertEqual(other.wait_for(1, seconds=1.5), [])
        finally:
            other.close()
            fixture.close()


if __name__ == "__main__":
    unittest.main()
