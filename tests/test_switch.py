"""A managed conversation that was released goes on in the engine session it had, in both gateways, so that switching
between conversations costs a restart of the engine and not a replay of the whole history (with a checkpoint, a restart
reads only what came after it)."""
import json
import shutil
import unittest
import urllib.error
import urllib.request

from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = ("python", "c")


def release(fixture, session):
    request = urllib.request.Request(fixture.url + "/v1/moirai/sessions/%s/release" % session, b"{}",
                                     {"Content-Type": "application/json"})
    urllib.request.urlopen(request).close()


def engines(fixture):
    return sorted(path.name for path in (fixture.root / "sessions").iterdir() if path.is_dir())


class SwitchTests(unittest.TestCase):
    def each(self, scenario, env=None, implementations=IMPLEMENTATIONS):
        for implementation in implementations:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, env)
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    @staticmethod
    def turn(fixture, text, session="new"):
        reply = fixture.run({"model": "fake", "moirai_session_id": session, "messages": [{"role": "user", "content": text}]})
        return reply, (reply["body"].get("moirai_session_id") if reply["status"] == 200 else None)

    def test_a_released_conversation_goes_on_in_its_engine_session(self):
        def scenario(fixture):
            reply, first = self.turn(fixture, "first chat")
            self.assertEqual(reply["status"], 200)
            [first_engine] = engines(fixture)
            release(fixture, first)
            reply, second = self.turn(fixture, "second chat")
            self.assertEqual(reply["status"], 200)
            self.assertEqual(len(engines(fixture)), 2)
            release(fixture, second)
            reply, again = self.turn(fixture, "back to the first", first)
            self.assertEqual((reply["status"], again), (200, first))
            self.assertIn(first_engine, engines(fixture))
            self.assertEqual(len(engines(fixture)), 2, "no engine session was made for the return: it started again")
            frames = (fixture.root / "sessions" / first_engine / "input_frames").read_bytes()
            self.assertEqual(frames.count(b"first chat"), 1, "the first message was read once, not again with the return")
            release(fixture, first)
            record = json.loads((fixture.root / "ownership" / first / "conversation.json").read_text())
            self.assertEqual(len(record["messages"]), 4)
        self.each(scenario)

    def test_a_conversation_edited_meanwhile_is_rendered_into_a_new_engine_session(self):
        def scenario(fixture):
            reply, session = self.turn(fixture, "edited chat")
            self.assertEqual(reply["status"], 200)
            [engine] = engines(fixture)
            release(fixture, session)
            record_path = fixture.root / "ownership" / session / "conversation.json"
            record = json.loads(record_path.read_text())
            record["messages"][0]["content"] = "an edited message"
            record_path.write_text(json.dumps(record, separators=(",", ":")))
            reply, again = self.turn(fixture, "go on", session)
            self.assertEqual((reply["status"], again), (200, session))
            self.assertNotIn(engine, engines(fixture), "the stale engine session was not resumed, and is gone")
        self.each(scenario, implementations=("c",))    # the Python gateway refuses a record that was edited by hand

    def test_an_engine_session_that_cannot_start_again_costs_a_replay_not_the_turn(self):
        def scenario(fixture):
            reply, session = self.turn(fixture, "lost chat")
            [engine] = engines(fixture)
            release(fixture, session)
            shutil.rmtree(fixture.root / "sessions" / engine)    # as a cleaner, or a disk that was emptied, would
            reply, again = self.turn(fixture, "go on", session)
            self.assertEqual((reply["status"], again), (200, session), reply)
            [now] = engines(fixture)
            self.assertNotEqual(now, engine)
        self.each(scenario, implementations=("c",))    # the Python gateway says that the session is gone

    def test_an_engine_session_that_failed_a_turn_is_not_resumed(self):
        def scenario(fixture):
            reply, session = self.turn(fixture, "first")
            self.assertEqual(reply["status"], 200)
            [engine] = engines(fixture)
            failed, _ = self.turn(fixture, "this one fails", session)
            self.assertNotEqual(failed["status"], 200)
            try:
                release(fixture, session)
            except urllib.error.HTTPError:
                pass    # the Python gateway holds the interrupted conversation until it is handled
            if fixture.implementation == "python":
                return
            reply, again = self.turn(fixture, "after the failure", session)
            self.assertEqual((reply["status"], again), (200, session))
            self.assertNotIn(engine, engines(fixture), "the engine session that took part of the failed turn is gone")
        self.each(scenario, {"FAKE_MOIRAE_FAIL_NTH": "2"})


if __name__ == "__main__":
    unittest.main()
