"""A managed conversation with the client's tools, for Granite-H and RWKV-7 (Qwen is in test_qwen_tools.py)."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
import urllib.error
import urllib.request

from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = tuple(os.environ.get("TEST_IMPLEMENTATIONS", "python,c").split(","))
MODELS = ("granite", "rwkv")
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
OTHER_TOOLS = [{"type": "function", "function": {
    "name": "get_time", "description": "The time", "parameters": {"type": "object", "properties": {}}}}]
INTRO = b"You may call only the listed tools"


class ManagedClientToolTests(unittest.TestCase):
    def each(self, scenario, model_names=MODELS):
        for implementation in IMPLEMENTATIONS:
            for model in model_names:
                with self.subTest(implementation=implementation, model=model):
                    fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_CLIENT_TOOL": "1"})
                    try:
                        scenario(fixture, model)
                    finally:
                        fixture.close()

    @staticmethod
    def first(fixture, model, tools=TOOLS, text="read it"):
        reply = fixture.run({"model": model, "tools": tools, "moirai_session_id": "new",
                             "messages": [{"role": "user", "content": text}]})
        assert reply["status"] == 200, reply
        message = reply["body"]["choices"][0]["message"]
        return reply["body"]["moirai_session_id"], message["tool_calls"][0]

    @staticmethod
    def results(fixture, model, session, call, tools=TOOLS, content="# The README"):
        return fixture.run({"model": model, "tools": tools, "moirai_session_id": session,
                            "messages": [{"role": "tool", "tool_call_id": call["id"], "content": content}]})

    @staticmethod
    def roles(fixture, session):
        path = fixture.root / "ownership" / session / "conversation.json"
        return [m["role"] for m in json.loads(path.read_text())["messages"]]

    @staticmethod
    def frames(fixture):
        return [bytes.fromhex(state["input_frames"]) for state in fixture.state()]

    @staticmethod
    def post(fixture, path):
        request = urllib.request.Request(fixture.url + path, b"{}", {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code

    def test_a_tool_round_and_a_follow_up_go_to_the_live_session(self):
        def scenario(fixture, model):
            session, call = self.first(fixture, model)
            answer = self.results(fixture, model, session, call)
            self.assertEqual(answer["status"], 200, answer)
            self.assertEqual(answer["body"]["choices"][0]["finish_reason"], "stop")
            self.assertIn("# The README", answer["body"]["choices"][0]["message"]["content"])
            follow = fixture.run({"model": model, "tools": TOOLS, "moirai_session_id": session,
                                  "messages": [{"role": "user", "content": "and now something else"}]})
            self.assertEqual(follow["status"], 200, follow)    # the fake engine calls the tool again: a new round
            self.assertEqual(follow["body"]["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(self.roles(fixture, session), ["user", "assistant", "tool_calls", "tool", "assistant",
                                                            "user", "assistant", "tool_calls"])
            [frames] = self.frames(fixture)
            self.assertEqual(frames.count(INTRO), 1)    # the tools were listed once: the session lived on
        self.each(scenario)

    def test_results_without_the_tools_are_refused(self):
        def scenario(fixture, model):
            session, call = self.first(fixture, model)
            refused = fixture.run({"model": model, "moirai_session_id": session,
                                   "messages": [{"role": "tool", "tool_call_id": call["id"], "content": "x"}]})
            self.assertEqual(refused["status"], 400, refused)
            self.assertIn("one new user message", refused["body"]["error"]["message"])
        self.each(scenario)

    def test_a_released_conversation_is_written_again_into_a_new_engine_session(self):
        def scenario(fixture, model):
            session, call = self.first(fixture, model)
            self.assertEqual(self.post(fixture, "/v1/moirai/sessions/%s/release" % session), 200)
            answer = self.results(fixture, model, session, call)
            self.assertEqual(answer["status"], 200, answer)
            text = answer["body"]["choices"][0]["message"]["content"]
            self.assertIn("read it", text)    # the question, the call and the result, as the model reads them
            self.assertIn("README.md" if model == "rwkv" else "read_file", text)
            self.assertIn("# The README", text)
            self.assertEqual(self.roles(fixture, session), ["user", "assistant", "tool_calls", "tool", "assistant"])
        self.each(scenario)

    def test_other_tools_start_the_conversation_over_in_a_new_session(self):
        def scenario(fixture, model):
            session, call = self.first(fixture, model)
            answer = self.results(fixture, model, session, call, tools=OTHER_TOOLS)
            self.assertEqual(answer["status"], 200, answer)
            self.assertIn("get_time", answer["body"]["choices"][0]["message"]["content"])
            self.assertEqual(len(self.frames(fixture)), 1)    # the first engine session was shut down
        self.each(scenario)

    def test_a_conversation_that_waits_for_its_results_can_be_suspended_and_goes_on(self):
        def scenario(fixture, model):
            session, call = self.first(fixture, model)
            self.assertEqual(self.post(fixture, "/v1/moirai/sessions/%s/suspend" % session), 200)
            self.assertEqual(fixture.state(), [])
            answer = self.results(fixture, model, session, call)
            self.assertEqual(answer["status"], 200, answer)
            [frames] = self.frames(fixture)
            self.assertEqual(frames.count(INTRO), 1)    # the same engine session, sent only the result
            if model == "granite":    # RWKV's result prompt has no ID
                self.assertIn(call["id"].encode(), frames)    # whose call the result answers
        self.each(scenario)

    def test_a_stateless_request_goes_on_with_a_plain_message_after_a_tool_round(self):
        def scenario(fixture, model):
            messages = [{"role": "user", "content": "read it"}]
            first = fixture.run({"model": model, "tools": TOOLS, "messages": messages})
            call = first["body"]["choices"][0]["message"]["tool_calls"][0]
            messages += [{"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": "# The README"}]
            answer = fixture.run({"model": model, "tools": TOOLS, "messages": messages})
            messages += [{"role": "assistant", "content": answer["body"]["choices"][0]["message"]["content"]},
                         {"role": "user", "content": "and now something else"}]
            follow = fixture.run({"model": model, "tools": TOOLS, "messages": messages})
            self.assertEqual(follow["status"], 200, follow)
        self.each(scenario)


    def test_both_gateways_send_the_engine_the_same(self):
        """The live turns, and the conversation written again after a release, byte for byte."""
        if set(IMPLEMENTATIONS) != {"python", "c"}:
            self.skipTest("needs both gateways")
        for model in MODELS:
            for release in (False, True):
                outcomes = []
                for implementation in IMPLEMENTATIONS:
                    fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_CLIENT_TOOL": "1"})
                    try:
                        session, call = self.first(fixture, model)
                        if release:    # a new engine session reads the record
                            self.post(fixture, "/v1/moirai/sessions/%s/release" % session)
                        answer = self.results(fixture, model, session, call)
                        text = answer["body"]["choices"][0]["message"]["content"].replace(call["id"], "<call>")
                        frames = [frame.replace(call["id"].encode(), b"<call>") for frame in self.frames(fixture)]
                        outcomes.append((text, frames, self.roles(fixture, session)))
                    finally:
                        fixture.close()
                self.assertEqual(outcomes[1], outcomes[0], (model, release))


    def test_results_are_taken_only_for_the_calls_of_the_reply_the_conversation_ends_with(self):
        def scenario(fixture, model):
            new = fixture.run({"model": model, "tools": TOOLS, "moirai_session_id": "new",
                               "messages": [{"role": "tool", "tool_call_id": "x", "content": "a result"}]})
            self.assertEqual(new["status"], 400, new)
            session, call = self.first(fixture, model)
            two = fixture.run({"model": model, "tools": TOOLS, "moirai_session_id": session, "messages": [
                {"role": "tool", "tool_call_id": call["id"], "content": "one"},
                {"role": "tool", "tool_call_id": call["id"], "content": "two"}]})
            self.assertEqual(two["status"], 409, two)
            self.assertIn("made 1 tool call", two["body"]["error"]["message"])
            self.assertEqual(self.roles(fixture, session), ["user", "assistant", "tool_calls"])    # nothing was written
            self.assertEqual(self.results(fixture, model, session, call)["status"], 200)    # and it still waits
            stray = self.results(fixture, model, session, call)    # the reply is answered now
            self.assertEqual(stray["status"], 409, stray)
            self.assertIn("not waiting", stray["body"]["error"]["message"])
            self.assertEqual(self.roles(fixture, session), ["user", "assistant", "tool_calls", "tool", "assistant"])
        self.each(scenario)

    def test_a_refused_request_does_not_end_the_wait_for_the_idle_suspend(self):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {
                    "FAKE_MOIRAE_CLIENT_TOOL": "1", "MOIRAI_LIFECYCLE_FORCE_PRESSURE": "1",
                    "MOIRAI_LIFECYCLE_IDLE_SECONDS": "0.5"})
                try:
                    session, call = self.first(fixture, "granite")
                    refused = fixture.run({"model": "granite", "tools": TOOLS, "moirai_session_id": session, "messages": [
                        {"role": "tool", "tool_call_id": call["id"], "content": "one"},
                        {"role": "tool", "tool_call_id": call["id"], "content": "two"}]})
                    self.assertEqual(refused["status"], 409, refused)
                    deadline = time.monotonic() + 15
                    while fixture.state() and time.monotonic() < deadline:
                        time.sleep(0.1)
                    self.assertEqual(fixture.state(), [])    # the engine was stopped, as without the refused request
                finally:
                    fixture.close()

    def test_the_conversations_own_system_text_comes_first_in_the_tools_prompt(self):
        if set(IMPLEMENTATIONS) != {"python", "c"}:
            self.skipTest("needs both gateways")
        with tempfile.TemporaryDirectory() as temp:
            prompt = Path(temp) / "system.txt"
            prompt.write_text("Answer in French.")
            for model in MODELS:
                outcomes = []
                for implementation in IMPLEMENTATIONS:
                    fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_CLIENT_TOOL": "1",
                                                              "MOIRAI_DEFAULT_SYSTEM_FILE": str(prompt)})
                    try:
                        session, call = self.first(fixture, model)
                        self.post(fixture, "/v1/moirai/sessions/%s/release" % session)    # written again, whole
                        answer = self.results(fixture, model, session, call)
                        text = answer["body"]["choices"][0]["message"]["content"]
                        self.assertLess(text.index("Answer in French."), text.index("You may call only the listed tools"))
                        outcomes.append([frame.replace(call["id"].encode(), b"<call>") for frame in self.frames(fixture)])
                    finally:
                        fixture.close()
                self.assertEqual(outcomes[1], outcomes[0], model)


if __name__ == "__main__":
    unittest.main()
