"""The chat client (moirai/chat.py) against both gateways, with the fake engine."""
import io
import json
import os
import subprocess
import sys
import unittest
import urllib.request
from pathlib import Path

from moirai import chat
from tests.test_parity import GatewayFixture

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATIONS = ("python", "c")


def run_chat(fixture, lines, *args, env=None):
    """The command line client, fed `lines` on standard input: (exit code, standard output, standard error)."""
    done = subprocess.run(
        [sys.executable, "-m", "moirai.chat", "--url", fixture.url, "--model", "fake", *args],
        input="".join(line + "\n" for line in lines), capture_output=True, text=True, cwd=ROOT, timeout=60,
        env=dict(os.environ, **(env or {})))
    return done.returncode, done.stdout, done.stderr


def conversations(fixture):
    with urllib.request.urlopen(fixture.url + "/v1/moirai/conversations") as response:
        return json.loads(response.read())["conversations"]


class ClientTests(unittest.TestCase):
    def each(self, scenario):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation)
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    def test_a_conversation_is_kept_by_the_gateway_and_released_on_quit(self):
        def scenario(fixture):
            code, out, err = run_chat(fixture, ["hello", "again", "/title My chat", "/history 2", "/quit"])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("echo: hello", out)
            self.assertIn("title set", out)
            self.assertIn("model> echo: again", out)
            [item] = conversations(fixture)
            self.assertEqual((item["title"], item["messages"], item["active"]), ("My chat", 4, False))
            # The second message went to the same conversation as one new user message (the fake echoes the prompt).
            with urllib.request.urlopen(fixture.url + "/v1/moirai/conversations/" + item["id"]) as response:
                roles = [m["role"] for m in json.loads(response.read())["messages"]]
            self.assertEqual(roles, ["user", "assistant", "user", "assistant"])
        self.each(scenario)

    def test_resume_shows_the_history_and_goes_on(self):
        def scenario(fixture):
            run_chat(fixture, ["first question", "/quit"])
            [item] = conversations(fixture)
            code, out, err = run_chat(fixture, ["second question", "/quit"], "--resume", item["id"][:6].lower())
            self.assertEqual((code, err), (0, ""))
            self.assertIn("you> first question", out)
            self.assertIn("model> echo: first question", out)
            self.assertIn("second question", out)    # the reply; a gateway that replays the conversation echoes all of it
            [again] = conversations(fixture)
            self.assertEqual((again["id"], again["messages"]), (item["id"], 4))
            code, out, _ = run_chat(fixture, ["/quit"], "--last")
            self.assertIn("conversation %s" % item["id"], out)
        self.each(scenario)

    def test_list_and_the_commands(self):
        def scenario(fixture):
            run_chat(fixture, ["one", "/quit"])
            code, out, _ = run_chat(fixture, [], "--list")
            self.assertEqual(code, 0)
            self.assertIn("1 msg" if False else "2 msg", out)
            code, out, _ = run_chat(fixture, ["/help", "/model", "/model nothing", "/frob", "/new", "/title x", "/quit"])
            self.assertIn("/resume ID", out)
            self.assertIn("fake  (current)", out)
            self.assertIn("! the gateway has no model nothing", out)
            self.assertIn("unknown command", out)
            self.assertIn("send a message first", out)
        self.each(scenario)

    def test_a_message_that_begins_with_a_slash_and_an_unreachable_gateway(self):
        def scenario(fixture):
            code, out, _ = run_chat(fixture, ["//not a command", "/quit"])
            self.assertIn("echo: /not a command", out)
        self.each(scenario)
        done = subprocess.run([sys.executable, "-m", "moirai.chat", "--url", "http://127.0.0.1:9", "--list"],
                              capture_output=True, text=True, cwd=ROOT, timeout=60)
        self.assertEqual(done.returncode, 1)
        self.assertIn("cannot reach the gateway", done.stderr)

    def test_an_open_conversation_of_another_client_is_refused_not_retried(self):
        def scenario(fixture):
            other = fixture.run({"messages": [{"role": "user", "content": "other"}], "moirai_session_id": "new"})
            code, out, err = run_chat(fixture, ["hello", "/quit"])
            self.assertIn("! release the active", out)    # refused, not retried
            request = urllib.request.Request(
                fixture.url + "/v1/moirai/sessions/%s/release" % other["body"]["moirai_session_id"], b"{}",
                {"Content-Type": "application/json"})
            urllib.request.urlopen(request).close()
        self.each(scenario)

    def test_file_attachments_and_multiline_paste(self):
        def scenario(fixture):
            path = Path(fixture.root) / "note.txt"
            path.write_text("file text")
            code, out, _ = run_chat(fixture, ["/file %s" % path, "about the file", "/paste", "line one", "line two", ".", "/quit"])
            self.assertIn("[File: %s]" % path, out)
            self.assertIn("file text", out)
            self.assertIn("line one\nline two", out)
        self.each(scenario)


class UnitTests(unittest.TestCase):
    def test_reasoning_is_split_at_its_end_marker_however_the_stream_is_cut(self):
        text = "I think so.\n</think>\n\nThe answer."
        for cut in range(1, len(text)):
            reasoning, parts = chat.Reasoning(True), []
            parts += reasoning.feed(text[:cut]) + reasoning.feed(text[cut:]) + reasoning.flush()
            self.assertEqual("".join(w for k, w in parts if k == "think"), "I think so.\n", cut)
            self.assertEqual("".join(w for k, w in parts if k == "answer"), "The answer.", cut)

    def test_a_reply_without_reasoning_is_all_answer(self):
        reasoning = chat.Reasoning(False)
        self.assertEqual(reasoning.feed("plain"), [("answer", "plain")])
        unfinished = chat.Reasoning(True)
        parts = unfinished.feed("never closed") + unfinished.flush()
        self.assertEqual("".join(words for kind, words in parts if kind == "think"), "never closed")
        self.assertEqual([kind for kind, _ in parts if kind != "think"], [])

    def test_events_are_shown_only_when_asked_for(self):
        out = io.StringIO()
        shown = chat.Chat(chat.Client("http://x"), out)
        shown._event("tool_call", {"tool": "clock/now", "arguments": "{}"})
        shown._event("tool_result", {"tool": "clock/now", "ok": True, "seconds": 0.02, "result": "12:00"})
        shown._event("wakeup", {"kind": "timer", "note": "tea", "reply": "Your tea is ready."})
        shown.show_events = False
        shown._event("tool_call", {"tool": "hidden", "arguments": "{}"})
        text = out.getvalue()
        self.assertIn("[clock/now {}]", text)
        self.assertIn("[clock/now: ok in 0.0 s]", text)
        self.assertIn("timer wake-up (tea): Your tea is ready.", text)
        self.assertNotIn("hidden", text)


if __name__ == "__main__":
    unittest.main()
