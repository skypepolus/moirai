"""Both gateways publish a model's tool calls on `events.subscribe`, with the same events."""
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

from moirai.native_wire import Unavailable
from tests.test_parity import GatewayFixture

ROOT = Path(__file__).resolve().parents[1]


class Stream:
    """A subscriber to the gateway's events (`events.subscribe`) that keeps what it receives, as (type, event)."""

    def __init__(self, fixture, conversation=None):
        self.events = []
        self.changed = threading.Condition()
        fields = {"conversation": conversation} if conversation else {}
        self.exchange = fixture.stream("events.subscribe", **fields)
        self.first = self.exchange.frame()
        self.subscribed = self.first == {"event": "subscribed"}
        if self.subscribed:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            while True:
                frame = self.exchange.frame()
                if frame is None:
                    return
                with self.changed:
                    self.events.append((frame.get("type"), {k: v for k, v in frame.items() if k != "event"}))
                    self.changed.notify_all()
        except (OSError, ValueError, Unavailable):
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

    def wait_for_type(self, name, seconds=20):
        deadline = time.time() + seconds
        with self.changed:
            while True:
                found = [(kind, event) for kind, event in self.events if kind == name]
                if found or time.time() >= deadline:
                    return found
                self.changed.wait(deadline - time.time())

    def close(self):
        self.exchange.close()


def shape(event):
    """An event without what differs between runs and gateways: the sequence, the clock, the conversation, the time taken."""
    kept = {key: value for key, value in event.items() if key not in ("sequence", "time", "conversation", "seconds")}
    return kept


class LiveEventTests(unittest.TestCase):
    def test_context_usage_reports_the_real_engine_percentage_in_both(self):
        outcomes = []
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {
                "FAKE_MOIRAE_TRACK_USAGE": "1",
                "FAKE_MOIRAE_CONTEXT_LIMIT": "1024",
            })
            stream = Stream(fixture)
            try:
                result = fixture.run({
                    "model": "qwen", "moirai_session_id": "new",
                    "messages": [{"role": "user", "content": "hello context"}],
                })
                self.assertEqual(result["status"], 200, (implementation, result))
                usage = stream.wait_for_type("context_usage", seconds=5)
                self.assertTrue(usage, (implementation, stream.events))
                event = usage[-1][1]
                self.assertEqual(event["context_tokens"], 1024)
                self.assertGreater(event["used_tokens"], 0)
                self.assertEqual(event["percent"], round(
                    min(100.0, event["used_tokens"] * 100.0 / 1024), 2))
                self.assertEqual(event["model"], "qwen")
                outcomes.append(shape(event))
            finally:
                stream.close()
                fixture.close()
        self.assertEqual(*outcomes)

    def test_reasoning_arrives_while_the_model_is_still_generating(self):
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_REASONING_STAGE": "1"})
            stream = Stream(fixture)
            result = []
            request = threading.Thread(
                target=lambda: result.append(fixture.run({
                    "model": "qwen", "moirai_session_id": "new",
                    "messages": [{"role": "user", "content": "think first"}],
                })), daemon=True)
            request.start()
            try:
                self.assertTrue(stream.subscribed, (implementation, stream.first))
                deadline = time.monotonic() + 10
                waiting = []
                while not waiting and time.monotonic() < deadline:
                    waiting = list((fixture.root / "sessions").glob("*/reasoning_waiting"))
                    if not waiting:
                        time.sleep(0.02)
                self.assertTrue(waiting, (implementation, "the fake model did not reach its held reasoning"))
                events = stream.wait_for_type("reasoning", seconds=2)
                self.assertTrue(events, (implementation, "reasoning was buffered until the reply ended"))
                self.assertTrue(request.is_alive(), (implementation, "the reply ended before the live event"))
                self.assertIn("Plannin", events[0][1]["text"])
            finally:
                for waiting in (fixture.root / "sessions").glob("*/reasoning_waiting"):
                    waiting.with_name("reasoning_release").touch()
                request.join(timeout=10)
                stream.close()
                fixture.close()
            self.assertEqual(result[0]["status"], 200, (implementation, result))

    def test_client_owned_tool_calls_are_published_live(self):
        call = ("<function=read_file>\n<parameter=path>\nREADME.md\n"
                "</parameter>\n</function>")
        tools = [{"type": "function", "function": {
            "name": "read_file", "parameters": {
                "type": "object", "properties": {"path": {"type": "string"}},
            },
        }}]
        outcomes = []
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([call])})
            stream = Stream(fixture)
            try:
                self.assertTrue(stream.subscribed, (implementation, stream.first))
                result = fixture.run({
                    "model": "qwen", "moirai_session_id": "new", "tools": tools,
                    "messages": [{"role": "user", "content": "read the file"}],
                })
                self.assertEqual(result["status"], 200, (implementation, result))
                calls = stream.wait_for_type("tool_call", seconds=5)
                self.assertEqual(len(calls), 1, (implementation, stream.events))
                event = calls[0][1]
                self.assertEqual((event["owner"], event["model"], event["tool"]),
                                 ("client", "qwen", "read_file"))
                self.assertEqual(json.loads(event["arguments"]), {"path": "README.md"})
                self.assertNotIn("result", event)
                outcomes.append(shape(event))
            finally:
                stream.close()
                fixture.close()
        self.assertEqual(*outcomes)

    def test_non_qwen_client_owned_tool_calls_are_published_live(self):
        tools = [{"type": "function", "function": {
            "name": "read_file", "parameters": {
                "type": "object", "properties": {"path": {"type": "string"}},
            },
        }}]
        outcomes = []
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_CLIENT_TOOL": "1"})
            stream = Stream(fixture)
            try:
                result = fixture.run({
                    "model": "granite", "moirai_session_id": "new", "tools": tools,
                    "messages": [{"role": "user", "content": "read the file"}],
                })
                self.assertEqual(result["status"], 200, (implementation, result))
                calls = stream.wait_for_type("tool_call", seconds=5)
                self.assertEqual(len(calls), 1, (implementation, stream.events))
                event = calls[0][1]
                self.assertEqual((event["owner"], event["model"], event["tool"]),
                                 ("client", "granite", "read_file"))
                self.assertEqual(json.loads(event["arguments"]), {"path": "README.md"})
                outcomes.append(shape(event))
            finally:
                stream.close()
                fixture.close()
        self.assertEqual(*outcomes)


@unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP dependencies required")
class ToolEventTests(unittest.TestCase):
    def run_both(self, env, tools=("echo",), session="new", message="use echo", conversation=None):
        outcomes = []
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, env, mcp=True, mcp_tools=tools)
            stream = Stream(fixture, conversation)
            try:
                self.assertTrue(stream.subscribed, (implementation, stream.first))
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
                [sys.executable, str(dashboard), "--home", home.name, "tools", "default", "--url", "unix:" + fixture.socket,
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

    def test_the_dashboard_finds_the_gateway_by_its_socket(self):
        sys.path.insert(0, str(ROOT.parent / "ananke" / "tools"))
        from dashboard import tools
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {})
            try:
                from dashboard import procs
                tree = {"moirae": ROOT / "none", "moirai": ROOT / "none"}
                with mock.patch.object(procs, "_environment", return_value={}):
                    found = [g for g in tools.gateways("default", tree) if g["socket"] == fixture.socket]
                self.assertEqual([g["target"] for g in found], ["unix:" + fixture.socket], implementation)
            finally:
                fixture.close()

    def test_a_stream_can_follow_one_conversation(self):
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_MCP_TOOL": "1"}, mcp=True)
            other = Stream(fixture, "0000000000000001")
            bad = Stream(fixture, "bad")
            try:
                self.assertTrue(other.subscribed, implementation)
                self.assertEqual((bad.first["event"], bad.first["error"]["code"]), ("error", "invalid_request"))
                fixture.run({"model": "granite", "moirai_session_id": "new",
                             "messages": [{"role": "user", "content": "use echo"}]})
                self.assertEqual(other.wait_for(1, seconds=1.5), [], implementation)
            finally:
                other.close()
                bad.close()
                fixture.close()


if __name__ == "__main__":
    unittest.main()
