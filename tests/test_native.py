"""The native protocol (NATIVE_PROTOCOL.md, moirai/native.py) against the Python gateway with the fake engine."""
import json
import os
import shutil
import socket
import stat
import struct
import tempfile
import threading
import time
import unittest

from moirai import native
from tests.test_parity import GatewayFixture

# The C gateway does not serve the native protocol yet; when it does, add "c" and the same exchanges run against it.
IMPLEMENTATIONS = tuple(os.environ.get("TEST_IMPLEMENTATIONS", "python").split(","))
CALL = "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
TOOLS = [{"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
USER = lambda text: {"role": "user", "content": text}


def connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(30)
    sock.connect(path)
    return sock


def send(sock, frame):
    body = json.dumps(frame).encode()
    sock.sendall(struct.pack(">I", len(body)) + body)


def receive(sock):
    """The next frame, or None once the gateway has closed the connection."""
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            return None
        header += chunk
    length, body = struct.unpack(">I", header)[0], b""
    while len(body) < length:
        body += sock.recv(length - len(body))
    return json.loads(body)


def exchange(fixture, request):
    """Sends a request and returns every frame the gateway answers with."""
    sock = connect(fixture.socket)
    try:
        send(sock, request)
        frames = []
        while True:
            frame = receive(sock)
            if frame is None:
                return frames
            frames.append(frame)
    finally:
        sock.close()


def op(name, **fields):
    return dict({"v": 1, "op": name}, **fields)


def turn(**fields):
    return op("turn", **fields)


def kinds(frames):
    return [frame.get("event") for frame in frames]


def joined(frames, kind="text"):
    return "".join(frame["text"] for frame in frames if frame.get("event") == kind)


def error_code(frames):
    assert len(frames) == 1, frames
    frame = frames[0]
    assert frame.get("event") == "error" or frame.get("ok") is False, frame
    return frame["error"]["code"]


class NativeTests(unittest.TestCase):
    def gateway(self, env=None, **options):
        for implementation in IMPLEMENTATIONS:
            fixture = GatewayFixture(implementation, env or {}, native=True, **options)
            self.addCleanup(fixture.close)
            return fixture

    def test_the_gateway_describes_itself(self):
        fixture = self.gateway()
        hello = exchange(fixture, {"v": 99, "op": "hello"})[0]    # the one operation that answers whatever v says
        self.assertEqual((hello["ok"], hello["protocol"], hello["gateway"]["implementation"]), (True, [1], "python"))
        self.assertIs(hello["features"]["cancel"], False)
        self.assertEqual(hello["limits"]["frame_bytes"], 32 * 1024 * 1024)
        models = exchange(fixture, op("models"))[0]
        self.assertEqual(models["default"], "fake")
        capabilities = {model["id"]: model["capabilities"] for model in models["models"]}
        self.assertEqual(sorted(capabilities), ["fake", "granite", "qwen", "rwkv"])
        self.assertTrue(capabilities["qwen"]["reasoning_control"] and capabilities["qwen"]["vision"])
        self.assertFalse(capabilities["fake"]["client_tools"])
        ready = exchange(fixture, op("ready"))[0]
        self.assertEqual((ready["ok"], ready["ready"], ready["status"]), (True, False, "not_loaded"))
        self.assertEqual(error_code(exchange(fixture, op("ready", model="nope"))), "not_found")
        self.assertIn("generations_started", exchange(fixture, op("metrics"))[0]["metrics"])
        self.assertIsNone(exchange(fixture, op("session.current"))[0]["session"])

    def test_a_request_the_gateway_cannot_take_is_an_error_frame(self):
        fixture = self.gateway()
        for request, code in (({"v": 2, "op": "models"}, "unsupported_version"), ({"op": "models"}, "unsupported_version"),
                              (op("nothing"), "unsupported"), (op("turn", input=USER("x"), model="nope"), "not_found"),
                              ({"v": 1, "op": 7}, "invalid_request")):
            with self.subTest(request=request):
                frames = exchange(fixture, request)
                self.assertEqual(error_code(frames), code)
        self.assertEqual(exchange(fixture, {"v": 2, "op": "models"})[0]["error"]["supported"], [1])
        self.assertFalse(exchange(fixture, {"v": 2, "op": "models"})[0]["ok"])
        self.assertEqual(exchange(fixture, op("turn", input=USER("x"), model="nope"))[0]["event"], "error",
                         "a streaming operation answers with an error event")

    def test_bad_frames_are_refused_and_the_gateway_goes_on(self):
        fixture = self.gateway({"MOIRAI_NATIVE_REQUEST_WAIT": "0.5"})
        for raw in (struct.pack(">I", 0), struct.pack(">I", 0xFFFFFFFF), struct.pack(">I", 8) + b"not json",
                    struct.pack(">I", 3) + b"[1]", struct.pack(">I", 2) + b"\xff\xfe"):
            with self.subTest(raw=raw):
                sock = connect(fixture.socket)
                sock.sendall(raw)
                self.assertEqual(receive(sock)["error"]["code"], "invalid_frame")
                self.assertIsNone(receive(sock), "and the connection is closed")
                sock.close()
        sock = connect(fixture.socket)    # connects and says nothing
        self.assertEqual(receive(sock)["error"]["code"], "timeout")
        sock.close()
        self.assertTrue(exchange(fixture, op("models"))[0]["ok"])

    def test_an_unmanaged_turn_is_a_plain_request(self):
        fixture = self.gateway()
        frames = exchange(fixture, turn(input=USER("hello")))
        self.assertEqual(frames[-1], {"event": "end", "finish": "stop"})
        self.assertEqual(joined(frames), "echo: hello")
        self.assertGreater(kinds(frames).count("text"), 1, "the reply arrives as the engine writes it")
        self.assertNotIn("started", kinds(frames))
        self.assertEqual(exchange(fixture, op("conversation.list"))[0]["conversations"][0]["messages"], 2,
                         "the gateway still keeps its record of the session")

    def test_a_managed_conversation_grows_at_its_end_and_a_turn_can_be_conditional(self):
        fixture = self.gateway()
        first = exchange(fixture, turn(conversation="new", input=USER("hello")))
        self.assertEqual(kinds(first)[0], "started")
        cid = first[0]["conversation"]
        self.assertRegex(cid, "^[0-9A-F]{16}$")
        self.assertEqual(first[0]["model"], "fake")
        self.assertEqual(first[-1], {"event": "end", "finish": "stop", "conversation": cid, "messages": 2})
        second = exchange(fixture, turn(conversation=cid.lower(), model="fake", input=USER("again"), expect_messages=2))
        self.assertEqual((joined(second), second[-1]["messages"]), ("echo: again", 4))
        stale = exchange(fixture, turn(conversation=cid, model="fake", input=USER("late"), expect_messages=2))
        self.assertEqual(error_code(stale), "conflict")
        self.assertEqual(stale[0]["error"]["messages"], 4)
        self.assertEqual(error_code(exchange(fixture, turn(conversation=cid, input=USER("x")))), "invalid_request")
        self.assertEqual(error_code(exchange(fixture, turn(conversation="new", input=USER("x"), expect_messages=0))),
                         "invalid_request")
        self.assertEqual(error_code(exchange(fixture, turn(conversation="12345", input=USER("x")))), "invalid_request")
        listed = exchange(fixture, op("conversation.list", limit=5))[0]["conversations"]
        self.assertEqual([(c["id"], c["messages"], c["active"]) for c in listed], [(cid, 4, True)])
        detail = exchange(fixture, op("conversation.get", id=cid))[0]
        self.assertEqual([m["role"] for m in detail["messages"]], ["user", "assistant", "user", "assistant"])
        self.assertEqual(error_code(exchange(fixture, op("conversation.get", id="0" * 16))), "not_found")
        self.assertEqual(error_code(exchange(fixture, op("conversation.get", id="zz"))), "invalid_request")
        self.assertEqual(exchange(fixture, op("session.current"))[0]["session"]["session_id"], cid)
        self.assertTrue(exchange(fixture, op("conversation.title", id=cid, title="Greetings"))[0]["ok"])
        self.assertEqual(exchange(fixture, op("conversation.list"))[0]["conversations"][0]["title"], "Greetings")
        self.assertEqual(error_code(exchange(fixture, op("conversation.title", id=cid, title=3))), "invalid_request")
        self.assertTrue(exchange(fixture, op("conversation.release", id=cid))[0]["ok"])
        self.assertEqual(error_code(exchange(fixture, op("conversation.release", id=cid))), "conversation_busy")
        self.assertEqual(error_code(exchange(fixture, op("conversation.suspend", id=cid))), "conversation_busy")

    def test_a_new_conversation_can_start_from_a_history(self):
        fixture = self.gateway()
        history = [{"role": "system", "content": "Be brief."}, USER("hi"), {"role": "assistant", "content": "hello"}]
        frames = exchange(fixture, turn(model="qwen", conversation="new", history=history, input=USER("again"),
                                        thinking=False))
        self.assertEqual(frames[-1]["event"], "end", frames)
        self.assertEqual(frames[-1]["messages"], 5)
        prompt = joined(frames)    # the fake engine answers with the prompt it read
        for text in ("Be brief.", "hi", "hello", "again"):
            self.assertIn(text, prompt)
        record = exchange(fixture, op("conversation.get", id=frames[0]["conversation"]))[0]["messages"]
        self.assertEqual([(m["role"], m["content"]) for m in record[:3]],
                         [("system", "Be brief."), ("user", "hi"), ("assistant", "hello")])
        self.assertEqual(error_code(exchange(fixture, turn(model="fake", conversation="new", history=history,
                                                           input=USER("x")))), "unsupported")
        self.assertEqual(error_code(exchange(fixture, turn(model="qwen", conversation=frames[0]["conversation"],
                                                           history=history, input=USER("x")))), "invalid_request")
        self.assertEqual(error_code(exchange(fixture, turn(model="qwen", history="no", input=USER("x")))),
                         "invalid_request")

    def test_reasoning_and_the_calls_to_the_clients_tools(self):
        fixture = self.gateway({"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        frames = exchange(fixture, turn(model="qwen", conversation="new", tools=TOOLS, input=USER("read it")))
        cid = frames[0]["conversation"]
        self.assertEqual(joined(frames, "reasoning"), "Plan it.\n")
        self.assertEqual(joined(frames), "Checking.\n\n", "the blank lines after the reasoning belong to neither")
        calls = [frame for frame in frames if frame["event"] == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0]["index"], calls[0]["name"], calls[0]["arguments"]), (0, "read_file", {"path": "README.md"}))
        self.assertTrue(calls[0]["id"].startswith("call_"))
        self.assertEqual(frames[-1]["finish"], "tool_calls")
        self.assertEqual(kinds(frames).index("tool_call"), len(frames) - 2, "the calls come last, then the end")
        wrong = exchange(fixture, turn(model="qwen", conversation=cid, tools=TOOLS, input={
            "role": "tool_results", "results": [{"call": calls[0]["id"], "content": "a"},
                                                {"call": "call_x", "content": "b"}]}))
        self.assertEqual(error_code(wrong), "conversation_busy", "all of the calls' results, and nothing else")
        right = exchange(fixture, turn(model="qwen", conversation=cid, tools=TOOLS, input={
            "role": "tool_results", "results": [{"call": calls[0]["id"], "content": "# README"}]}))
        self.assertEqual((right[-1]["event"], right[-1]["finish"]), ("end", "stop"), right)
        self.assertIn("# README", joined(right, "reasoning") + joined(right))
        for request in (turn(model="qwen", conversation="new", tools=TOOLS, input={"role": "tool_results", "results": [
                            {"call": "call_x", "content": "b"}]}),
                        turn(model="qwen", tools=TOOLS, input={"role": "tool_results", "results": []}),
                        turn(model="fake", tools=TOOLS, input=USER("x")), turn(model="qwen", tools="read", input=USER("x")),
                        turn(model="qwen", input={"role": "assistant", "content": "x"}), turn(model="qwen", input="x")):
            with self.subTest(request=request):
                self.assertEqual(error_code(exchange(fixture, request)), "invalid_request")

    def test_without_thinking_everything_is_the_answer(self):
        fixture = self.gateway({"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        frames = exchange(fixture, turn(model="qwen", conversation="new", tools=TOOLS, input=USER("read it"),
                                        thinking=False, effort="low"))
        self.assertNotIn("reasoning", kinds(frames))
        self.assertTrue(joined(frames).startswith("Plan it."))
        self.assertEqual(error_code(exchange(fixture, turn(model="qwen", effort="loud", input=USER("x")))),
                         "invalid_request")

    def test_how_a_reply_ends(self):
        for env, check in (({"FAKE_MOIRAE_REPLY_ETB": "1"}, lambda frames: self.assertEqual(frames[-1]["finish"], "length")),
                           ({"FAKE_MOIRAE_REPLY_FAIL": "1"}, lambda frames: self.assertEqual(
                               (frames[-1]["event"], frames[-1]["error"]["code"]), ("error", "engine_failed"))),
                           ({"FAKE_MOIRAE_MAX_PROMPT": "3"}, lambda frames: self.assertEqual(
                               error_code(frames), "context_length_exceeded"))):
            with self.subTest(env=env):
                fixture = self.gateway(env)
                frames = exchange(fixture, turn(input=USER("a prompt that is long")))
                check(frames)
                self.assertEqual(frames[-1]["event"] in ("end", "error"), True, "exactly one terminal frame, last")
                self.assertEqual(sum(frame["event"] in ("end", "error") for frame in frames), 1)

    def test_a_busy_gateway_refuses_and_a_client_that_goes_away_does_not_stop_the_reply(self):
        fixture = self.gateway({"FAKE_MOIRAE_HOLD_REPLY": "1"})
        sessions = fixture.root / "sessions"
        first = connect(fixture.socket)
        send(first, turn(input=USER("first")))
        deadline = time.monotonic() + 15
        while not any((directory / "waiting").exists() for directory in sessions.iterdir()):
            self.assertLess(time.monotonic(), deadline, "the engine did not start")
            time.sleep(0.05)
        refused = exchange(fixture, turn(input=USER("second")))
        self.assertEqual((error_code(refused), refused[0]["error"]["retry_after"]), ("queue_full", 1))
        first.close()    # detaches: the gateway finishes the reply on its own
        stop = threading.Event()

        def release():    # every engine session the gateway starts from now on is let go as well
            while not stop.is_set():
                for directory in sessions.iterdir():
                    (directory / "release").touch()
                time.sleep(0.05)

        thread = threading.Thread(target=release, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(stop.set)
        deadline = time.monotonic() + 15
        while True:
            frames = exchange(fixture, turn(input=USER("third")))
            if frames[-1]["event"] == "end":
                break
            self.assertEqual(error_code(frames), "queue_full")
            self.assertLess(time.monotonic(), deadline, "the first reply never finished")
            time.sleep(0.1)
        self.assertEqual(joined(frames), "echo: third")
        self.assertEqual(exchange(fixture, op("metrics"))[0]["metrics"]["disconnects_drained"], 1)

    def test_events_follow_the_gateway_and_can_be_filtered(self):
        fixture = self.gateway()
        everything, filtered = connect(fixture.socket), connect(fixture.socket)
        send(everything, op("events.subscribe"))
        send(filtered, op("events.subscribe", conversation="00000000000000bb"))
        self.assertEqual(receive(everything), {"event": "subscribed"})
        self.assertEqual(receive(filtered), {"event": "subscribed"})
        ask = connect(fixture.socket)
        send(ask, op("approval.request", conversation="00000000000000AA", tool="run_command", summary="run: make"))
        pending = receive(ask)
        self.assertEqual(pending["event"], "pending")
        event = receive(everything)
        self.assertEqual((event["event"], event["type"], event["conversation"], event["approval"]),
                         ("gateway", "approval_request", "00000000000000AA", pending["approval"]["id"]))
        self.assertIn("sequence", event)
        filtered.settimeout(1.0)
        with self.assertRaises(socket.timeout):    # an event of another conversation is not delivered
            receive(filtered)
        for sock in (ask, everything, filtered):
            sock.close()
        self.assertEqual(error_code(exchange(fixture, op("events.subscribe", conversation="x"))), "invalid_request")

    def test_an_approval_is_answered_by_someone_else_or_withdrawn_by_closing(self):
        fixture = self.gateway()
        listing = lambda: exchange(fixture, op("approval.list"))[0]["approvals"]
        ask = connect(fixture.socket)
        send(ask, op("approval.request", conversation="00000000000000AA", tool="edit_file", summary="edit a.py",
                     detail="--- a\n+++ b", can_suspend=True))
        pending = receive(ask)["approval"]
        self.assertEqual((pending["state"], pending["detail"]), ("pending", "--- a\n+++ b"))
        self.assertEqual([entry["id"] for entry in listing()], [pending["id"]])
        decided = exchange(fixture, op("approval.decide", id=pending["id"], decision="suspend", by="dashboard"))[0]
        self.assertEqual((decided["ok"], decided["approval"]["state"], decided["approval"]["by"]),
                         (True, "suspend", "dashboard"))
        last = receive(ask)
        self.assertEqual((last["event"], last["approval"]["state"]), ("decided", "suspend"))
        self.assertIsNone(receive(ask))
        ask.close()
        again = exchange(fixture, op("approval.decide", id=pending["id"], decision="approve"))
        self.assertEqual((error_code(again), again[0]["error"]["approval"]["state"]), ("conflict", "suspend"))
        gone = connect(fixture.socket)
        send(gone, op("approval.request", conversation="00000000000000AA", tool="run_command", summary="run"))
        key = receive(gone)["approval"]["id"]
        gone.close()    # the client left: its question is taken back
        deadline = time.monotonic() + 10
        while listing():
            self.assertLess(time.monotonic(), deadline, "the approval was not withdrawn")
            time.sleep(0.1)
        withdrawn = exchange(fixture, op("approval.decide", id=key, decision="approve"))
        self.assertEqual(withdrawn[0]["error"]["approval"]["state"], "withdrawn")
        self.assertEqual(error_code(exchange(fixture, op("approval.decide", id=key, decision="maybe"))), "invalid_request")
        self.assertEqual(error_code(exchange(fixture, op("approval.decide", id="0" * 16, decision="deny"))), "not_found")
        self.assertEqual(error_code(exchange(fixture, op("approval.request", conversation="AA", tool=3, summary=""))),
                         "invalid_request")


class SocketTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="mn-", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.path = os.path.join(self.directory, "s")

    def server(self, path=None):
        return native.NativeServer(path or self.path, None, None, None, "fake")

    def test_the_socket_is_private_and_one_gateway_holds_it(self):
        first = self.server()
        first.start()
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        with self.assertRaisesRegex(ValueError, "another gateway"):
            self.server().start()
        self.assertTrue(os.path.exists(self.path), "a second gateway leaves the first one's socket alone")
        first.close()
        self.assertFalse(os.path.exists(self.path), "a clean shutdown removes the socket")
        stale = socket.socket(socket.AF_UNIX)    # what a gateway that was killed leaves behind
        stale.bind(self.path)
        stale.close()
        again = self.server()
        again.start()
        again.close()

    def test_a_path_that_cannot_be_used_is_refused(self):
        with self.assertRaisesRegex(ValueError, "longer than"):
            self.server(os.path.join(self.directory, "x" * 100)).start()
        with self.assertRaisesRegex(ValueError, "absolute"):
            self.server("relative.sock").start()
        open(self.path, "w").close()
        with self.assertRaisesRegex(ValueError, "not a socket"):
            self.server().start()
        os.unlink(self.path)
        os.chmod(self.directory, 0o755)
        with self.assertRaisesRegex(ValueError, "only its owner"):
            self.server().start()

    def test_the_directory_of_a_default_path_is_made_private(self):
        path = os.path.join(self.directory, "run", "moirai.sock")
        server = self.server(path)
        server.start()
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode), 0o700)
        server.close()


if __name__ == "__main__":
    unittest.main()
