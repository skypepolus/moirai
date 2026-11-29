"""Wake-ups: the scheduler against a stand-in coordinator, and the whole path through the gateway.

The model arms a timer with the real `moirai-timers` MCP server (through the fake engine, whose model calls the
tool it is told to), the gateway's scheduler notices that it is due, wakes the conversation with the note and
publishes what the model answered on /v1/moirai/events.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FAKE = ROOT / "tests" / "fake_moirae.py"
TIMERS = ROOT / "build" / "moirai-timers"
C_GATEWAY = ROOT / (os.environ.get("MOIRAI_BIN") or "build/moirai")
OTHER = "FEDCBA9876543210"


def entry(identifier, **fields):
    now = time.time()
    return dict({"id": identifier, "kind": "timer", "conversation": OTHER, "created": now - 10, "due": now - 1,
                 "note": "look at the build", "model": "granite", "state": "pending"}, **fields)


class FakeCoordinator:
    """Stands in for the Coordinator: records the wake-ups it is asked to run and what to do with each."""

    def __init__(self):
        self.calls = []
        self.behaviour = None

    def wake(self, item, message, on_start):
        from moirai.wakeups import WakeDeferred

        self.calls.append((item["id"], message))
        action = self.behaviour(item) if self.behaviour else "run"
        if action == "defer":
            raise WakeDeferred("another session is active in the gateway")
        if action == "fail-before":
            raise RuntimeError("the engine failed to start")
        on_start()
        if action == "fail-after":
            raise RuntimeError("the backend failed while generating")
        return {"text": "noted", "finish": "ETX"}


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        from moirai import wakeups

        self.wakeups = wakeups
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "wake", "schedule.json")
        self.config = dict(wakeups.DEFAULTS, state_file=self.path, max_per_day=3, retry_seconds=0.05,
                           grace_seconds=60)
        self.schedule = wakeups.Schedule(self.path)
        self.coordinator = FakeCoordinator()
        self.bus = wakeups.EventBus()
        self.events = self.bus.subscribe()
        self.scheduler = wakeups.WakeScheduler(self.coordinator, self.config, self.bus)

    def write(self, *entries):
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        with open(self.path, "w") as target:
            json.dump({"version": 1, "entries": list(entries)}, target)
        os.chmod(self.path, 0o600)

    def state_of(self, identifier):
        return {item["id"]: item["state"] for item in self.schedule.pending() + self._all()}[identifier]

    def _all(self):
        with open(self.path) as source:
            return json.load(source)["entries"]

    def drain(self):
        found = []
        while not self.events.empty():
            found.append(self.events.get_nowait())
        return found

    def test_a_due_wakeup_is_delivered_once_and_published(self):
        self.write(entry("w1"), entry("w2", due=time.time() + 3600))
        published = self.scheduler.tick()
        self.assertEqual([(event["type"], event["id"]) for event in published], [("wakeup", "w1")])
        self.assertEqual(published[0]["reply"], "noted")
        self.assertEqual(published[0]["conversation"], OTHER)
        self.assertEqual(self.drain()[0]["note"], "look at the build")
        self.assertEqual([call[0] for call in self.coordinator.calls], ["w1"])
        self.assertIn("look at the build", self.coordinator.calls[0][1])
        self.assertIn("not from the user", self.coordinator.calls[0][1])
        self.assertEqual({item["id"]: item["state"] for item in self._all()}, {"w1": "fired", "w2": "pending"})
        self.assertEqual(self.scheduler.tick(), [])  # nothing is delivered twice
        self.assertEqual(len(self.coordinator.calls), 1)

    def test_a_busy_gateway_defers_and_tries_again_after_the_retry_time(self):
        self.write(entry("w1"))
        self.coordinator.behaviour = lambda item: "defer"
        self.assertEqual(self.scheduler.tick(), [])
        self.assertEqual(self.scheduler.tick(), [])  # still inside the retry time: not even asked
        self.assertEqual(len(self.coordinator.calls), 1)
        self.assertEqual(self.state_of("w1"), "pending")
        time.sleep(0.1)
        self.coordinator.behaviour = None
        self.assertEqual([event["type"] for event in self.scheduler.tick()], ["wakeup"])
        self.assertEqual(self.state_of("w1"), "fired")

    def test_a_wakeup_that_cannot_be_delivered_for_the_grace_time_is_dropped_with_the_reason(self):
        self.write(entry("w1", due=time.time() - 120))
        self.coordinator.behaviour = lambda item: "defer"
        self.scheduler._reasons["w1"] = "another session is active in the gateway"
        (event,) = self.scheduler.tick()
        self.assertEqual(event["type"], "wakeup_failed")
        self.assertIn("dropped", event["error"])
        self.assertIn("another session is active", event["error"])
        self.assertEqual(self.state_of("w1"), "dropped")
        self.assertEqual(self.coordinator.calls, [])

    def test_the_daily_limit_drops_a_wakeup_without_waking_anyone(self):
        now = time.time()
        woken = [entry("f%d" % i, state="fired", finished=now - 60, created=now - 100) for i in range(3)]
        self.write(*woken, entry("w1"))
        (event,) = self.scheduler.tick()
        self.assertEqual(event["type"], "wakeup_failed")
        self.assertIn("limit of 3", event["error"])
        self.assertEqual(self.coordinator.calls, [])
        self.assertEqual(self.state_of("w1"), "dropped")

    def test_a_failure_before_the_turn_drops_it_and_a_failure_during_it_is_reported_as_fired(self):
        self.write(entry("w1"), entry("w2", due=time.time() - 0.5))
        self.coordinator.behaviour = lambda item: "fail-before" if item["id"] == "w1" else "fail-after"
        events = self.scheduler.tick()
        self.assertEqual([event["type"] for event in events], ["wakeup_failed", "wakeup_failed"])
        self.assertEqual(self.state_of("w1"), "dropped")
        self.assertEqual(self.state_of("w2"), "fired")  # the turn had started: it is never run again
        self.assertEqual(self.scheduler.tick(), [])

    def test_a_cancelled_wakeup_is_never_delivered(self):
        self.write(entry("w1", state="cancelled", finished=time.time()))
        self.assertEqual(self.scheduler.tick(), [])
        self.assertEqual(self.coordinator.calls, [])

    def test_a_schedule_that_is_not_private_is_refused(self):
        self.write(entry("w1"))
        os.chmod(self.path, 0o644)
        with self.assertRaises(self.wakeups.WakeError):
            self.schedule.due(time.time())

    def test_events_reach_every_subscriber_and_a_slow_one_loses_the_oldest(self):
        slow = self.bus.subscribe()
        for number in range(self.wakeups.EventBus.LIMIT + 5):
            self.bus.publish({"type": "wakeup", "number": number})
        self.assertEqual(slow.qsize(), self.wakeups.EventBus.LIMIT)
        self.assertEqual(slow.get_nowait()["number"], 5)
        self.bus.unsubscribe(slow)
        self.assertEqual(self.bus.subscribers(), 1)

    def test_the_configuration_is_checked(self):
        servers = {"timers": {"command": "x", "allowed_tools": ["timer"]}}
        models = {"granite": {"mcp_orchestration": {"tools": ["timers/timer"]}}}
        validate = self.wakeups.validate_config
        checked = validate({}, models, servers)
        self.assertEqual((checked["server"], checked["max_per_day"]), ("timers", 20))
        self.assertTrue(checked["state_file"].endswith("/wakeups/schedule.json"))
        for bad in ({"server": "nope"}, {"max_per_day": 0}, {"max_per_day": 1.5}, {"poll_seconds": 0},
                    {"grace_seconds": 1}, {"state_file": "relative.json"}, {"surprise": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate(bad, models, servers)
        with self.assertRaises(ValueError):
            validate({}, {"plain": {}}, servers)  # no model could arm one


class Stream:
    """A client of GET /v1/moirai/events."""

    def __init__(self, port, query=""):
        self.events = []
        self.changed = threading.Condition()
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        self.connection.request("GET", "/v1/moirai/events" + query)
        self.response = self.connection.getresponse()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        name, data = None, None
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

    def wait(self, kind, seconds=30):
        deadline = time.time() + seconds
        with self.changed:
            while True:
                for name, data in self.events:
                    if name == kind:
                        return data
                left = deadline - time.time()
                if left <= 0:
                    return None
                self.changed.wait(left)

    def close(self):
        self.connection.close()


@unittest.skipUnless(TIMERS.exists(), "run `make build/moirai-timers` first")
class GatewayCase(unittest.TestCase):
    """A gateway over the fake engine whose model arms a timer of `seconds` when it is told to.

    `implementation` is the Python gateway or, in the subclasses that say "c", build/moirai: both run every scenario.
    """

    seconds = 2
    implementation = "python"

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="wake-", dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "sessions").mkdir(mode=0o700)
        self.state = self.root / "wake" / "schedule.json"
        command = lambda role: [sys.executable, str(FAKE), role]
        model = {role: command(role) for role in ("session_create", "backend", "shutdown")}
        model.update(input_frontend=command("input"), output_frontend=command("output"),
                     chat_template="granite-4.0-h-small",
                     mcp_orchestration={"tools": ["timers/timer", "timers/alarm"], "max_rounds": 2})
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        config = {
            "models": {"granite": model}, "ready_timeout": 20, "reply_timeout": 20, "queue_limit": 0,
            "session_root": str(self.root / "sessions"), "ownership_root": str(self.root / "ownership"),
            "mcp_servers": {"timers": {"command": str(TIMERS), "args": [], "env": {},
                                       "allowed_tools": ["timer", "alarm"], "timeout": 20}},
            "wakeups": {"server": "timers", "state_file": str(self.state), "max_per_day": 5, "poll_seconds": 0.1,
                        "retry_seconds": 0.2, "grace_seconds": 30},
        }
        (self.root / "config.json").write_text(json.dumps(config))
        env = dict(os.environ, FAKE_MOIRAE_ROOT=str(self.root / "sessions"), FAKE_MOIRAE_MCP_TOOL="1",
                   FAKE_MOIRAE_MCP_NAME="timers/timer", FAKE_MOIRAE_MCP_TRIGGER="set a timer|timer fired|<tool_response>",
                   FAKE_MOIRAE_MCP_ARGS=json.dumps({"operation": "set", "seconds": self.seconds,
                                                    "note": "check the build"}))
        if self.implementation == "c":
            if not C_GATEWAY.exists():
                self.skipTest("build/moirai is not built")
            launch = [str(C_GATEWAY)]
        else:
            launch = [sys.executable, "-m", "moirai"]
        self.process = subprocess.Popen(
            launch + ["--config", str(self.root / "config.json"), "--port", str(self.port)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(self.stop)
        for _ in range(150):
            if self.process.poll() is not None:
                self.fail("the gateway exited: " + self.process.stderr.read().decode())
            try:
                self.request("GET", "/health")
                break
            except OSError:
                time.sleep(0.1)

    def stop(self):
        self.process.stderr.close()
        self.process.terminate()
        self.process.wait(timeout=30)

    def request(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            connection.request(method, path, json.dumps(body) if body is not None else None,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read() or b"null")
        except http.client.RemoteDisconnected:
            self.process.terminate()
            self.fail("the gateway closed the connection:\n" + self.process.stderr.read().decode()[-2000:])
        finally:
            connection.close()

    def chat(self, text, session="new"):
        status, body = self.request("POST", "/v1/chat/completions", {
            "model": "granite", "moirai_session_id": session, "messages": [{"role": "user", "content": text}]})
        self.assertEqual(status, 200, body)
        return body

    def record(self, conversation):
        return json.loads((self.root / "ownership" / conversation / "conversation.json").read_text())

    def entries(self):
        return json.loads(self.state.read_text())["entries"]

class GatewayWakeupTests(GatewayCase):
    def test_the_model_arms_a_timer_and_is_woken_with_its_note(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        reply = self.chat("please set a timer for the build")
        self.assertEqual(reply["choices"][0]["message"]["content"], "MCP remembered answer")
        conversation = reply["moirai_session_id"]
        (armed,) = self.entries()
        self.assertEqual((armed["conversation"], armed["model"], armed["note"], armed["state"]),
                         (conversation, "granite", "check the build", "pending"))
        event = stream.wait("wakeup")
        self.assertIsNotNone(event, "the wake-up never arrived")
        self.assertEqual((event["conversation"], event["note"], event["model"], event["kind"]),
                         (conversation, "check the build", "granite", "timer"))
        self.assertEqual(event["reply"], "MCP remembered answer")
        # Delivered once; the model's attempt to arm another timer while answering was refused.
        (fired,) = self.entries()
        self.assertEqual(fired["state"], "fired")
        messages = self.record(conversation)["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        self.assertIn("[Your timer fired]", messages[2]["content"])
        self.assertIn("check the build", messages[2]["content"])
        if self.implementation == "python":    # only the Python gateway keeps tool events in the record
            refused = messages[3]["tool_events"][0]["result"]
            self.assertTrue(refused["isError"])
            self.assertIn("being answered", json.dumps(refused))

    def test_a_conversation_that_was_released_is_reopened_for_its_wakeup(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        conversation = self.chat("set a timer")["moirai_session_id"]
        status, _ = self.request("POST", "/v1/moirai/sessions/%s/release" % conversation)
        self.assertEqual(status, 200)
        event = stream.wait("wakeup")
        self.assertIsNotNone(event)
        self.assertEqual(event["conversation"], conversation)
        self.assertEqual(len(self.record(conversation)["messages"]), 4)

    def test_a_stream_can_follow_one_conversation(self):
        first = self.chat("set a timer")["moirai_session_id"]
        other = Stream(self.port, "?conversation=" + OTHER)
        self.addCleanup(other.close)
        mine = Stream(self.port, "?conversation=" + first.lower())
        self.addCleanup(mine.close)
        self.assertIsNotNone(mine.wait("wakeup"))
        self.assertIsNone(other.wait("wakeup", seconds=0.5))
        self.assertEqual(self.request("GET", "/v1/moirai/events?conversation=bad")[0], 400)


class DeferralTests(GatewayCase):
    seconds = 6  # long enough to start another conversation before the timer is due

    def test_a_wakeup_waits_while_another_conversation_is_active(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        first = self.chat("set a timer")["moirai_session_id"]
        self.request("POST", "/v1/moirai/sessions/%s/release" % first)
        second = self.chat("something else", session="new")["moirai_session_id"]  # active now
        time.sleep(8)  # the timer is due; the other conversation is in the way
        self.assertIsNone(stream.wait("wakeup", seconds=0.1))
        self.assertEqual(self.entries()[0]["state"], "pending")
        self.request("POST", "/v1/moirai/sessions/%s/release" % second)
        event = stream.wait("wakeup", seconds=20)
        self.assertIsNotNone(event, "the wake-up was not delivered once the gateway was free")
        self.assertEqual(event["conversation"], first)


class ScheduleScenarioTests(GatewayCase):
    """What the scheduler does with entries written into the schedule, whichever gateway reads them."""

    def write_schedule(self, *items):
        self.state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.state.with_suffix(".tmp")
        temporary.write_text(json.dumps({"version": 1, "entries": list(items)}))
        os.chmod(temporary, 0o600)
        os.replace(temporary, self.state)

    def state_of(self, identifier):
        return {item["id"]: item["state"] for item in self.entries()}[identifier]

    def wait_for_state(self, identifier, state, seconds=15):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.state_of(identifier) == state:
                return True
            time.sleep(0.1)
        return False

    def test_the_daily_limit_drops_a_wakeup_without_waking_anyone(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        now = time.time()
        woken = [entry("f%d" % i, state="fired", finished=now - 60, created=now - 100) for i in range(5)]
        self.write_schedule(*woken, entry("w1"))
        event = stream.wait("wakeup_failed")
        self.assertIsNotNone(event)
        self.assertEqual((event["id"], event["conversation"], event["model"]), ("w1", OTHER, "granite"))
        self.assertIn("dropped: the limit of 5 wake-ups in 24 hours is used up", event["error"])
        self.assertEqual(self.state_of("w1"), "dropped")

    def test_a_wakeup_that_is_too_late_is_dropped(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        self.write_schedule(entry("w1", due=time.time() - 120))    # the grace time is 30 seconds
        event = stream.wait("wakeup_failed")
        self.assertIsNotNone(event)
        self.assertEqual(event["error"], "dropped: it could not be delivered for 30 seconds")
        self.assertEqual(self.state_of("w1"), "dropped")

    def test_a_model_that_is_not_configured_drops_the_wakeup(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        self.write_schedule(entry("w1", model="nobody"))
        event = stream.wait("wakeup_failed")
        self.assertIsNotNone(event)
        self.assertEqual(event["error"], "dropped: the model of the wake-up is not configured: nobody")
        self.assertEqual(self.state_of("w1"), "dropped")

    def test_a_cancelled_or_future_wakeup_is_left_alone(self):
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        self.write_schedule(entry("w1", state="cancelled", finished=time.time()), entry("w2", due=time.time() + 3600))
        time.sleep(1.5)
        self.assertEqual(stream.events, [])
        self.assertEqual({item["id"]: item["state"] for item in self.entries()},
                         {"w1": "cancelled", "w2": "pending"})

    def test_a_schedule_that_is_not_private_does_not_stop_the_gateway(self):
        self.write_schedule(entry("w1", due=time.time() + 3600))
        os.chmod(self.state, 0o644)
        time.sleep(0.5)
        self.assertEqual(self.request("GET", "/health")[0], 200)
        os.chmod(self.state, 0o600)
        stream = Stream(self.port)
        self.addCleanup(stream.close)
        self.write_schedule(entry("w2", model="nobody"))
        self.assertIsNotNone(stream.wait("wakeup_failed"))    # it is read again once it is private


class CGatewayWakeupTests(GatewayWakeupTests):
    implementation = "c"


class CDeferralTests(DeferralTests):
    implementation = "c"


class CScheduleScenarioTests(ScheduleScenarioTests):
    implementation = "c"


class ConfigurationTests(unittest.TestCase):
    """--check-config accepts and refuses the same `wakeups` sections in both gateways."""

    MODEL = {role: "/bin/echo" for role in ("session_create", "backend", "input_frontend", "output_frontend",
                                            "shutdown")}

    def config(self, directory, wakeups, orchestrating=True):
        model = dict(self.MODEL, chat_template="granite-4.0-h-small")
        if orchestrating:
            model["mcp_orchestration"] = {"tools": ["timers/timer"]}
        path = Path(directory) / "config.json"
        path.write_text(json.dumps({
            "models": {"granite": model}, "session_root": directory + "/engines",
            "ownership_root": directory + "/sessions",
            "mcp_servers": {"timers": {"command": "/bin/echo", "allowed_tools": ["timer"]}}, "wakeups": wakeups}))
        return path

    def check(self, implementation, path):
        launch = [sys.executable, "-m", "moirai"] if implementation == "python" else [str(C_GATEWAY)]
        done = subprocess.run(launch + ["--config", str(path), "--check-config"], cwd=ROOT, capture_output=True,
                              text=True, env=dict(os.environ, MOIRAI_PATH="/tmp/moirai-wake-check"))
        return done.returncode, done.stderr

    def test_both_accept_and_refuse_the_same_sections(self):
        good = ({}, {"server": "timers", "max_per_day": 3, "poll_seconds": 0.5, "grace_seconds": 60,
                     "retry_seconds": 1, "state_file": "/tmp/moirai-wake-check/schedule.json"})
        bad = ({"server": "nope"}, {"max_per_day": 0}, {"max_per_day": 1001}, {"poll_seconds": 0},
               {"poll_seconds": 61}, {"grace_seconds": 1}, {"retry_seconds": 4000}, {"state_file": "relative.json"},
               {"state_file": "/tmp/dir/"}, {"surprise": 1}, {"server": 3})
        for implementation in ("python", "c"):
            if implementation == "c" and not C_GATEWAY.exists():
                continue
            with tempfile.TemporaryDirectory() as directory:
                for section in good:
                    with self.subTest(implementation=implementation, section=section):
                        self.assertEqual(self.check(implementation, self.config(directory, section))[0], 0)
                for section in bad:
                    with self.subTest(implementation=implementation, section=section):
                        code, error = self.check(implementation, self.config(directory, section))
                        self.assertNotEqual(code, 0)
                        self.assertIn("wakeups", error)
                with self.subTest(implementation=implementation, section="no model arms one"):
                    code, error = self.check(implementation, self.config(directory, {}, orchestrating=False))
                    self.assertNotEqual(code, 0)
                    self.assertIn("mcp_orchestration", error)


@unittest.skipUnless(TIMERS.exists(), "run `make build/moirai-timers` first")
class WithoutWakeupsTests(unittest.TestCase):
    def test_the_event_stream_is_not_there_when_wakeups_are_not_configured(self):
        from moirai import config as gateway_config

        with self.assertRaises(ValueError):
            gateway_config.validate({"models": {"plain": {}}, "wakeups": {"server": "timers"}})


if __name__ == "__main__":
    unittest.main()
