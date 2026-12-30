"""The native protocol (NATIVE_PROTOCOL.md; moirai/native.py, src/native.c) with the fake engine: what the recorded exchanges
(test_native_recorded.py) cannot say, because it needs two connections at once or a client that goes away, and the checks of
the Python gateway's own socket code."""
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import sqlite3
import stat
import struct
import subprocess
import tempfile
import threading
import time
import unittest

from moirai import native
from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = tuple(os.environ.get("TEST_IMPLEMENTATIONS", "python,c").split(","))
CALL = "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
MUSE_CALL = ('<atem:function_calls>\n<atem:invoke name="read_file">\n'
             '<atem:parameter name="path">README.md</atem:parameter>\n'
             '</atem:invoke>\n</atem:function_calls>')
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
    pieces = []
    for frame in frames:
        if frame.get("event") == "retract" and frame.get("channel") == kind:
            pieces = []
        elif frame.get("event") == kind:
            pieces.append(frame["text"])
    return "".join(pieces)


def error_code(frames):
    assert len(frames) == 1, frames
    frame = frames[0]
    assert frame.get("event") == "error" or frame.get("ok") is False, frame
    return frame["error"]["code"]


def install_qwen_checkpoint(fixture):
    engine = next(
        path for path in (fixture.root / "sessions").iterdir()
        if (path / "input_frames").exists())
    metadata = bytearray(296)
    metadata[:8] = b"MOIRAE01"
    metadata[8:12] = (4).to_bytes(4, "little")
    metadata[12:16] = (296).to_bytes(4, "little")
    metadata[16:24] = int(engine.name, 16).to_bytes(8, "little")
    metadata[32:40] = (12).to_bytes(8, "little")
    metadata[40:48] = (64).to_bytes(8, "little")
    metadata[48:52] = (128).to_bytes(4, "little")
    model = b"qwen3.8-27b"
    metadata[200:200 + len(model)] = model
    metadata[264:268] = b"fp16"
    (engine / "context.meta").write_bytes(metadata)
    (engine / "history.tokens").write_bytes(
        struct.pack("<64I", *range(64)))
    (engine / "backend.lock").touch(mode=0o600)
    payload = b"SSSSCCCC"
    checkpoint = struct.pack(
        "<8sIIIIQQQ32s",
        b"MAMBAST1", 1, 80, 0, 1, 10, 4, 4, b"M" * 32)
    (engine / "mamba.state").write_bytes(checkpoint + payload)
    (engine / "attention.kv").write_bytes(b"parent-kv-state")
    for name in ("context.meta", "history.tokens",
                 "mamba.state", "attention.kv"):
        (engine / name).chmod(0o600)
    return engine


def install_history_indexes(fixture, conversation_id):
    from moirai import history, history_vectors

    root = fixture.root / "ownership"
    history.rebuild(str(root), conversation_id)
    messages, digest = history._snapshot(
        str(root / conversation_id), conversation_id)
    path = root / conversation_id / history_vectors.INDEX_NAME
    with sqlite3.connect(path) as database:
        database.execute(
            "CREATE TABLE metadata (version INTEGER NOT NULL, "
            "conversation_id TEXT NOT NULL, digest TEXT NOT NULL, "
            "model TEXT NOT NULL)")
        database.execute(
            "CREATE TABLE chunks (position INTEGER NOT NULL, "
            "start INTEGER NOT NULL, end INTEGER NOT NULL, "
            "vector BLOB NOT NULL)")
        database.execute(
            "CREATE TABLE progress (message_count INTEGER NOT NULL)")
        database.execute(
            "INSERT INTO metadata VALUES (?, ?, ?, ?)",
            (history_vectors.INDEX_VERSION, conversation_id, digest,
             "embedding-v1"))
        database.execute(
            "INSERT INTO progress VALUES (?)", (len(messages),))
        database.execute(
            "INSERT INTO chunks VALUES (0, 0, 5, ?)",
            (struct.pack("<3f", 1.0, 0.0, 0.0),))
    path.chmod(0o600)
    return digest


class NativeTests(unittest.TestCase):
    def each(self, scenario, env=None, **options):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, env or {}, native=True, **options)
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    def test_a_plain_request_keeps_its_record_in_the_python_gateway(self):
        fixture = GatewayFixture("python", {}, native=True)
        self.addCleanup(fixture.close)
        frames = exchange(fixture, turn(input=USER("hello")))
        self.assertEqual(frames[-1], {"event": "end", "finish": "stop"})
        self.assertGreater(kinds(frames).count("text"), 1, "the reply arrives as the engine writes it")
        self.assertEqual(exchange(fixture, op("conversation.list"))[0]["conversations"][0]["messages"], 2)

    def test_fork_clones_clean_engine_state_and_switches_the_child(self):
        def scenario(fixture):
            frames = exchange(fixture, turn(
                model="qwen", conversation="new", input=USER("hello")))
            source = frames[0]["conversation"]
            engine = install_qwen_checkpoint(fixture)
            original = (engine / "attention.kv").read_bytes()
            digest = install_history_indexes(fixture, source)

            forked = fixture.native("conversation.fork", id=source)
            self.assertTrue(forked.get("ok"), forked)
            self.assertEqual((forked["mode"], forked["state_kind"]),
                             ("state", "qwen"))
            child = forked["conversation_id"]
            self.assertEqual(forked["history_indexes"], [
                "history.sqlite3", "history-vectors.sqlite3"])
            child_history = fixture.root / "ownership" / child
            for name in ("history.sqlite3", "history-vectors.sqlite3"):
                with sqlite3.connect(
                        fixture.root / "ownership" / source / name) as database:
                    row = database.execute(
                        "SELECT conversation_id, digest FROM metadata").fetchone()
                    self.assertEqual(row, (source, digest))
                with sqlite3.connect(child_history / name) as database:
                    row = database.execute(
                        "SELECT conversation_id, digest FROM metadata").fetchone()
                    self.assertEqual(row, (child, digest))
            from moirai import history
            self.assertEqual(
                history.search(
                    str(fixture.root / "ownership"), child, "hello"
                )["results"][0]["message_index"], 0)
            cloned = fixture.root / "sessions" / child
            self.assertNotEqual(
                (engine / "attention.kv").stat().st_ino,
                (cloned / "attention.kv").stat().st_ino)
            self.assertEqual((cloned / "attention.kv").read_bytes(), original)
            self.assertEqual(
                int.from_bytes((cloned / "context.meta").read_bytes()[16:24], "little"),
                int(child, 16))
            self.assertTrue((cloned / "backend.lock").is_file())
            self.assertEqual(
                list((fixture.root / "ownership").glob(".fork-*")), [])
            self.assertEqual(
                list((fixture.root / "sessions").glob(".fork-*")), [])

            continued = exchange(fixture, turn(
                model="qwen", conversation=child, input=USER("branch")))
            self.assertEqual(continued[0]["conversation"], child)
            child_record = fixture.native(
                "conversation.get", id=child)
            source_record = fixture.native(
                "conversation.get", id=source)
            self.assertEqual(len(child_record["messages"]), 4)
            self.assertEqual(len(source_record["messages"]), 2)
            self.assertEqual(child_record["model"], "qwen")
            self.assertEqual((engine / "attention.kv").read_bytes(), original)
            fixture.release(child)
        self.each(scenario, {"FAKE_MOIRAE_CONTROL": "1"})

    def test_fork_omits_a_stale_history_index_without_dropping_state(self):
        def scenario(fixture):
            frames = exchange(fixture, turn(
                model="qwen", conversation="new", input=USER("source")))
            source = frames[0]["conversation"]
            install_qwen_checkpoint(fixture)
            install_history_indexes(fixture, source)
            with sqlite3.connect(
                    fixture.root / "ownership" / source / "history.sqlite3") as database:
                database.execute("UPDATE metadata SET digest = ?", ("0" * 64,))
            forked = fixture.native("conversation.fork", id=source)
            self.assertTrue(forked.get("ok"), forked)
            self.assertEqual(forked["mode"], "state")
            self.assertEqual(forked["history_indexes"], [
                "history-vectors.sqlite3"])
            self.assertIn("history.sqlite3", forked["history_index_fallback"])
            child = fixture.root / "ownership" / forked["conversation_id"]
            self.assertFalse((child / "history.sqlite3").exists())
            self.assertTrue((child / "history-vectors.sqlite3").is_file())
        self.each(scenario, {"FAKE_MOIRAE_CONTROL": "1"})

    def test_fork_failure_leaves_the_source_resumable(self):
        fixture = GatewayFixture(
            "python", {"FAKE_MOIRAE_CONTROL": "1"})
        try:
            first = exchange(fixture, turn(
                model="fake", conversation="new", input=USER("source")))
            source = first[0]["conversation"]
            refused = fixture.native("conversation.fork", id=source)
            self.assertFalse(refused.get("ok"), refused)
            self.assertEqual(
                fixture.native("conversation.get", id=source)["messages"],
                [{"role": "user", "content": "source"},
                 {"role": "assistant", "content": "<think>echo: source"}])
            continued = exchange(fixture, turn(
                model="fake", conversation=source, input=USER("again")))
            self.assertEqual(continued[0]["conversation"], source)
            self.assertEqual(
                len(fixture.native(
                    "conversation.get", id=source)["messages"]), 4)
            fixture.release(source)
        finally:
            fixture.close()

    def test_fork_keeps_the_source_resumable_when_shutdown_fails(self):
        def scenario(fixture):
            first = exchange(fixture, turn(
                model="qwen", conversation="new", input=USER("source")))
            source = first[0]["conversation"]
            forked = fixture.native("conversation.fork", id=source)
            if fixture.implementation == "python":
                self.assertFalse(forked.get("ok"), forked)
            else:
                self.assertTrue(forked.get("ok"), forked)
            continued = exchange(fixture, turn(
                model="qwen", conversation=source, input=USER("again")))
            self.assertEqual(continued[0]["conversation"], source)
            self.assertGreaterEqual(
                len(fixture.native(
                    "conversation.get", id=source)["messages"]), 4)
        self.each(scenario, {"FAKE_MOIRAE_SHUTDOWN_FAIL": "1"})

    def test_fork_accepts_a_clean_suspended_conversation(self):
        def scenario(fixture):
            frames = exchange(fixture, turn(
                model="qwen", conversation="new", input=USER("hello")))
            source = frames[0]["conversation"]
            current = fixture.native("session.current")["session"]
            self.assertEqual(current["session_id"], source)
            install_qwen_checkpoint(fixture)
            forked = fixture.native("conversation.fork", id=source)
            self.assertTrue(forked.get("ok"), forked)
            self.assertEqual(
                (forked["mode"], forked["state_kind"]), ("state", "qwen"))
            child = forked["conversation_id"]
            continued = exchange(fixture, turn(
                model="qwen", conversation=child, input=USER("branch")))
            self.assertEqual(continued[0]["conversation"], child)
            fixture.release(child)
        self.each(scenario, {
            "MOIRAI_LIFECYCLE_QWEN_STOP_ON_EVERY_TURN": "1"})

    def test_replay_progress_reaches_both_native_gateways(self):
        def scenario(fixture):
            frames = exchange(fixture, turn(model="fake", input=USER("replay me")))
            self.assertEqual(
                [frame for frame in frames if frame.get("event") == "progress"],
                [
                    {"event": "progress", "kind": "replay", "phase": "replaying",
                     "current": 2048, "total": 8192},
                    {"event": "progress", "kind": "replay", "phase": "replaying",
                     "current": 8192, "total": 8192},
                ])
        self.each(scenario, {"FAKE_MOIRAE_REPLAY_PROGRESS": "1"})

    def test_newly_rendered_history_is_replay_but_its_next_turn_is_prefill(self):
        def scenario(fixture):
            first = exchange(fixture, turn(
                model="qwen", conversation="new", input=USER("continue"),
                history=[USER("earlier"), {"role": "assistant", "content": "noted"}]))
            self.assertEqual(first[0]["event"], "started", first)
            session = first[0]["conversation"]
            second = exchange(fixture, turn(model="qwen", conversation=session, input=USER("next")))
            for frames, kind in ((first, "replay"), (second, "prefill")):
                self.assertEqual(frames[-1]["event"], "end", frames)
                self.assertEqual([(f["kind"], f["current"]) for f in frames if f["event"] == "progress"],
                                 [(kind, 2048), (kind, 8192)])
                self.assertNotIn("2048/8192", joined(frames))
            fixture.release(session)
        self.each(scenario, {"FAKE_MOIRAE_REPLAY_PROGRESS": "prefill"})

    def test_only_advancing_replay_counts_extend_the_reply_deadline(self):
        def scenario(fixture):
            config = json.loads(fixture.config_path.read_text())
            config["reply_timeout"] = 1
            fixture.config_path.write_text(json.dumps(config))
            fixture.restart()
            frames = exchange(fixture, turn(model="fake", conversation="new", input=USER("rebuild")))
            self.assertEqual([f["current"] for f in frames if f["event"] == "progress"], [0, 1, 2, 3])
            self.assertEqual(frames[-1]["event"], "error", frames)
            self.assertIn("no progress", frames[-1]["error"]["message"])
            self.assertEqual(joined(frames), "")
            session = frames[0]["conversation"]
            self.assertEqual(fixture.native("conversation.get", id=session)["messages"], [])

        # Processing takes longer than one idle window, then the count sticks.
        steps = [[0, "0/5"], [.4, "1/5"], [.4, "2/5"], [.4, "3/5"],
                 [.35, "3/5"], [.35, "2/5"], [.35, "3/5"], [.35, "5/5"]]
        self.each(scenario, {"FAKE_MOIRAE_REPLAY_STEPS": json.dumps(steps)})

    def test_a_busy_gateway_refuses_and_a_client_that_goes_away_does_not_stop_the_reply(self):
        def scenario(fixture):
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
            try:
                deadline = time.monotonic() + 15
                while True:
                    frames = exchange(fixture, turn(input=USER("third")))
                    if frames[-1]["event"] == "end":
                        break
                    self.assertEqual(error_code(frames), "queue_full")
                    self.assertLess(time.monotonic(), deadline, "the first reply never finished")
                    time.sleep(0.1)
            finally:
                stop.set()
                thread.join()
            self.assertEqual(joined(frames), "echo: third")
            self.assertEqual(exchange(fixture, op("metrics"))[0]["metrics"]["disconnects_drained"], 1)
        self.each(scenario, {"FAKE_MOIRAE_HOLD_REPLY": "1"})

    def test_killed_c_client_worker_does_not_reopen_generation_capacity(self):
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_HOLD_REPLY": "1"})
        try:
            first = connect(fixture.socket)
            send(first, turn(input=USER("first")))
            deadline = time.monotonic() + 10
            while not list(Path(fixture.root / "sessions").glob("*/waiting")):
                self.assertLess(time.monotonic(), deadline, "the engine did not start")
                time.sleep(.05)
            children = subprocess.run(
                ["ps", "-axo", "pid=,ppid=,command="],
                capture_output=True, text=True, check=True).stdout.splitlines()
            worker = next(int(line.split(None, 2)[0]) for line in children
                          if len(line.split(None, 2)) == 3 and
                          line.split(None, 2)[1] == str(fixture.process.pid) and
                          "er-native-client" in line)
            os.kill(worker, signal.SIGKILL)
            first.close()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                refused = exchange(fixture, turn(input=USER("second")))
                if refused[-1].get("error", {}).get("code") == "queue_full":
                    break
                time.sleep(.05)
            else:
                self.fail("the crashed worker cleared the generation reservation")
            for directory in Path(fixture.root / "sessions").iterdir():
                (directory / "release").touch()
            stop = threading.Event()

            def release_replies():
                while not stop.is_set():
                    for directory in Path(fixture.root / "sessions").iterdir():
                        (directory / "release").touch()
                    time.sleep(.05)

            releaser = threading.Thread(target=release_replies, daemon=True)
            releaser.start()
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    reply = exchange(fixture, turn(input=USER("third")))
                    if reply[-1].get("event") == "end":
                        break
                    self.assertEqual(reply[-1].get("error", {}).get("code"), "queue_full")
                    time.sleep(.05)
                else:
                    self.fail("the drained generation never released capacity")
            finally:
                stop.set()
                releaser.join()
            self.assertEqual(joined(reply), "echo: third")
        finally:
            fixture.close()

    def test_events_follow_the_gateway_and_can_be_filtered(self):
        def scenario(fixture):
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
        self.each(scenario)

    def test_reasoning_is_split_at_its_end_marker_however_the_stream_is_cut(self):
        text = "I think so.\n</think>\n\nThe answer."
        for cut in range(1, len(text)):
            split = native.Reasoning(True)
            parts = split.feed(text[:cut]) + split.feed(text[cut:]) + split.flush()
            self.assertEqual("".join(w for k, w in parts if k == "reasoning"), "I think so.\n", cut)
            self.assertEqual("".join(w for k, w in parts if k == "text"), "The answer.", cut)
        unfinished = native.Reasoning(True)
        self.assertEqual(unfinished.feed("plan</th"), [("reasoning", "plan")])
        self.assertEqual(unfinished.flush(), [("reasoning", "</th")])

    def test_reasoning_channels_follow_the_template_not_the_model_name_or_switch(self):
        implicit = ({"FAKE_MOIRAE_QWEN_CALLS": "[]"}, "Plan it.\n", "Checking.\n\n", "Plan it.\n</think>\n\nChecking.\n\n")
        explicit = ({"FAKE_MOIRAE_MUSE_CALLS": "[]"}, "Planning.", "Checking.", "<think>Planning.</think>Checking.")
        plain = ({"FAKE_MOIRAE_SHORT_REPLY": "1"}, "", "ok", "ok")
        for template, (env, plan, answer, saved) in (
                ("qwen3.5-27b", implicit), ("granite-4.2-30b-512k-kivi8-g128", implicit),
                ("deepseek-r1-distill-llama-70b", implicit), ("deepseek-v2-lite-chat", plain),
                ("rwkv7-1.5b-20260805", plain), ("muse-glimmer-1.5-30b", plain),
                ("muse-glimmer-1.5-30b", explicit), ("muse-glimmer-1.5-30b-kivi8-g128", explicit)):
            def scenario(fixture):
                frames = exchange(fixture, turn(model="fake", conversation="new", input=USER("answer")))
                self.assertEqual((joined(frames, "reasoning"), joined(frames)), (plan, answer), frames)
                record = fixture.native("conversation.get", id=frames[0]["conversation"])
                self.assertEqual(record["messages"][-1], {"role": "assistant", "content": saved})
            with self.subTest(template=template, plan=plan):
                self.each(scenario, env, chat_template=template)

    def test_muse_tool_without_self_channel_never_streams_the_call_body(self):
        def scenario(fixture):
            frames = exchange(fixture, turn(model="fake", conversation="new", input=USER("read it"), tools=TOOLS))
            self.assertEqual((joined(frames, "reasoning"), joined(frames)), ("", "Checking."), frames)
            self.assertEqual(frames[-2]["arguments"], {"path": "README.md"})
            record = fixture.native("conversation.get", id=frames[0]["conversation"])
            self.assertEqual(record["messages"][-2], {"role": "assistant", "content": "Checking."})
        self.each(scenario, {"FAKE_MOIRAE_MUSE_DIRECT": "1", "FAKE_MOIRAE_MUSE_CALLS": json.dumps([MUSE_CALL])},
                  chat_template="muse-glimmer-1.5-30b")

    def test_tool_repair_reopens_reasoning_without_replaying_it_as_answer_text(self):
        def scenario(fixture):
            frames = exchange(fixture, turn(
                model="qwen", conversation="new", input=USER("read it"), tools=TOOLS,
                stream_tools_text=True))
            self.assertEqual(joined(frames, "reasoning"), "Plan it.\nPlan it.\n", frames)
            self.assertEqual(joined(frames), "Checking.\n\n")
            self.assertTrue(any(
                frame.get("event") == "retract" and frame.get("channel") == "text"
                for frame in frames), frames)
            self.assertEqual(frames[-2]["arguments"], {"path": "README.md"})
        self.each(scenario, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps(["<function=read_file>bad"]),
                             "FAKE_MOIRAE_QWEN_REPAIR_CALLS": json.dumps([CALL]),
                             "FAKE_MOIRAE_ROLLBACK": "1", "FAKE_MOIRAE_TRACK_USAGE": "1"})

    def test_reasoning_is_published_on_the_dashboard_event_stream(self):
        def scenario(fixture, model, plan):
            events = connect(fixture.socket)
            self.addCleanup(events.close)
            send(events, op("events.subscribe"))
            self.assertEqual(receive(events), {"event": "subscribed"})
            frames = exchange(fixture, turn(
                model=model, conversation="new", tools=TOOLS, input=USER("read it")))
            self.assertEqual(joined(frames, "reasoning"), plan)
            conversation = frames[0]["conversation"]
            events.settimeout(5)
            chunks = []
            while len("".join(event["text"] for event in chunks)) < len(plan):
                event = receive(events)
                self.assertEqual(event["type"], "reasoning", event)
                chunks.append(event)
            self.assertEqual("".join(event["text"] for event in chunks), plan)
            for shown in chunks:
                self.assertEqual((shown["event"], shown["type"], shown["conversation"], shown["model"]),
                                 ("gateway", "reasoning", conversation, model))
                self.assertLessEqual(len(shown["text"].encode("utf-8")), 2000)
            events.close()
        self.each(lambda fixture: scenario(fixture, "qwen", "Plan it.\n"),
                  {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        self.each(lambda fixture: scenario(fixture, "fake", "Planning."),
                  {"FAKE_MOIRAE_MUSE_CALLS": json.dumps([MUSE_CALL])}, chat_template="muse-glimmer-1.5-30b")

    def test_an_approval_is_answered_by_someone_else_or_withdrawn_by_closing(self):
        def scenario(fixture):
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
        self.each(scenario)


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
