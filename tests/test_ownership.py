import json
import os
import re
import select
import socket
import stat
import subprocess
import sys
import tempfile
import time
import shutil
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moirai.native_wire import Gateway, Unavailable  # noqa: E402

FAKE = str(ROOT / "tests" / "fake_moirae.py")


# While post-turn compaction is being validated, both OpenAI proxies send the per-turn opt-out on every request
# (moirai/moirai/proxy.py, moirai/src/proxy.c; NATIVE_PROTOCOL.md), so proxy turns compact nothing and these
# proxy-path tests of compaction, transfer and retrieval semantics no longer hold. The same semantics are covered
# against the native path by tests.test_compaction. See TODO.md item 1: when the opt-out is lifted, drop these
# skips and delete test_proxy_turns_compact_nothing_while_the_opt_out_is_in_effect.
SKIP_PROXY_COMPACTION = unittest.skip(
    "skipped while the OpenAI proxies opt out of compaction (TODO.md item 1); the native coverage is tests.test_compaction")


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sessions = self.root / "engine"
        self.sessions.mkdir()
        self.ownership = self.root / "ownership"
        cmd = lambda role: [sys.executable, FAKE, role]
        model = {role: cmd(role) for role in ("session_create", "backend", "shutdown")}
        model.update(input_frontend=cmd("input"), output_frontend=cmd("output"),
                     chat_template="qwen2.5-32b")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"models": {"fake": model, "other": model},
                                           "session_root": str(self.sessions),
                                           "ownership_root": str(self.ownership),
                                           "ready_timeout": 5, "reply_timeout": 5}))
        self.env = dict(os.environ, FAKE_MOIRAE_ROOT=str(self.sessions))
        self.processes = []
        self.addCleanup(self.cleanup_processes)
        self.socket_directory = tempfile.mkdtemp(prefix="mn-", dir="/tmp")    # a socket's path is limited
        self.addCleanup(shutil.rmtree, self.socket_directory, ignore_errors=True)
        self.socket = os.path.join(self.socket_directory, "s")
        self.gateway = Gateway(self.socket)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = "http://127.0.0.1:%d" % self.port

    def cleanup_processes(self):
        for directory in self.sessions.iterdir():
            (directory / "stop").touch()
            (directory / "release").touch()
        for proc in self.processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not any((d / "backend.sock").exists() for d in self.sessions.iterdir()):
                return
            time.sleep(0.05)

    def terminal(self, *args):
        proc = subprocess.Popen([sys.executable, "-m", "moirai.terminal", "--config",
                                 str(self.config), "--model", "fake", *args],
                                cwd=ROOT, env=self.env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.processes.append(proc)
        return proc

    def start_terminal(self, *args):
        proc = self.terminal(*args)
        self.assertTrue(select.select([proc.stdout], [], [], 10)[0], "terminal did not start")
        first = proc.stdout.readline()
        match = re.search(r"Session: ([0-9A-F]{16})", first)
        self.assertIsNotNone(match, first)
        return proc, match.group(1)

    def start_gateway(self):
        proc = subprocess.Popen([sys.executable, "-m", "moirai", "--config", str(self.config),
                                 "--socket", self.socket],
                                cwd=ROOT, env=self.env, stderr=subprocess.DEVNULL)
        self.processes.append(proc)
        deadline = time.monotonic() + 10
        while True:
            if proc.poll() is not None:
                self.fail("gateway exited during startup")
            try:
                if self.gateway.unary({"op": "hello"}).get("ok"):
                    break
            except (Unavailable, OSError):
                pass
            if time.monotonic() > deadline:
                self.fail("gateway did not start")
            time.sleep(0.05)
        proxy = subprocess.Popen([sys.executable, "-m", "moirai.proxy", "--socket", self.socket,
                                  "--port", str(self.port), "--stateless", "unmanaged"],
                                 cwd=ROOT, env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes.append(proxy)
        while True:
            if proxy.poll() is not None:
                self.fail("proxy exited during startup")
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return
            except OSError:
                if time.monotonic() > deadline:
                    self.fail("proxy did not start")
                time.sleep(0.05)

    def native(self, op, **fields):
        return self.gateway.unary(dict(fields, op=op))

    def release(self, session_id):
        reply = self.native("conversation.release", id=session_id)
        self.assertTrue(reply["ok"], reply)

    def current(self):
        return self.native("session.current")["session"]

    def request(self, path, body):
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=15)

    def completion(self, session_id, text, model="fake", stream=False):
        return self.request("/v1/chat/completions",
                            {"model": model, "messages": [{"role": "user", "content": text}],
                             "moirai_session_id": session_id, "stream": stream})

    def test_terminal_gateway_handoff_and_contention(self):
        self.start_gateway()
        terminal, session_id = self.start_terminal()
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(session_id, "second")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("owned by another", conflict.exception.read().decode())
        self.assertIsNone(terminal.poll())

        terminal.stdin.write("first\n/quit\n")
        terminal.stdin.flush()
        _, stderr = terminal.communicate(timeout=10)
        self.assertEqual(terminal.returncode, 0, stderr)
        directory = self.sessions / session_id
        with self.completion(session_id, "second") as response:
            result = json.load(response)
        self.assertEqual(result["moirai_session_id"], session_id)
        self.assertEqual(result["choices"][0]["message"]["content"], "echo: second")
        competing = self.terminal("--resume", session_id)
        _, stderr = competing.communicate(input="", timeout=10)
        self.assertNotEqual(competing.returncode, 0)
        self.assertIn("owned by another", stderr)

        self.release(session_id)
        resumed = self.terminal("--resume", session_id)
        stdout, stderr = resumed.communicate(input="third\n/quit\n", timeout=10)
        self.assertEqual(resumed.returncode, 0, stderr)
        self.assertIn("assistant> echo: third", stdout)
        self.assertEqual((directory / "input_modes").read_text(), "raw\nnormal\nnormal\n")
        self.assertTrue((directory / "log").read_text().endswith("third\n"))
        record = json.loads((self.ownership / session_id / "session.json").read_text())
        self.assertEqual((record["status"], record["turns"]), ("clean", 3))
        state_dir = self.ownership / session_id
        self.assertEqual(stat.S_IMODE(state_dir.stat().st_mode), 0o700)
        for path in (state_dir / "owner.lock", state_dir / "session.json"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertNotIn("first", json.dumps(record))

    def test_gateway_new_streaming_and_explicit_release(self):
        self.start_gateway()
        with self.completion("new", "one", stream=True) as response:
            session_id = response.headers["X-Moirai-Session-Id"]
            self.assertIn("data: [DONE]", response.read().decode())
        self.assertRegex(session_id, r"^[0-9A-F]{16}$")
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion("new", "another")
        self.assertEqual(conflict.exception.code, 409)
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.request("/v1/chat/completions",
                         {"model": "fake", "messages": [{"role": "user", "content": "ordinary"}]})
        self.assertEqual(conflict.exception.code, 409)
        self.release(session_id)

    def test_managed_request_rejects_full_transcript(self):
        self.start_gateway()
        body = {"model": "fake", "moirai_session_id": "new",
                "messages": [{"role": "user", "content": "one"},
                             {"role": "assistant", "content": "answer"},
                             {"role": "user", "content": "two"}]}
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/v1/chat/completions", body)
        self.assertEqual(error.exception.code, 400)
        self.assertIn("one new user message", error.exception.read().decode())
        self.assertEqual(list(self.sessions.iterdir()), [])

    def test_gateway_regular_session_can_be_identified_and_handed_off(self):
        self.start_gateway()
        with self.request("/v1/chat/completions",
                          {"model": "fake", "messages": [{"role": "user", "content": "first"}]}) as response:
            self.assertIn("first", json.load(response)["choices"][0]["message"]["content"])
        current = self.current()
        session_id = current["session_id"]
        self.assertEqual((current["model"], current["managed"]), ("fake", False))
        self.release(session_id)
        terminal = self.terminal("--resume", session_id)
        stdout, stderr = terminal.communicate(input="second\n/quit\n", timeout=10)
        self.assertEqual(terminal.returncode, 0, stderr)
        self.assertIn("assistant> echo: second", stdout)

    def test_crashed_owner_cannot_be_resumed_automatically(self):
        terminal, session_id = self.start_terminal()
        terminal.kill()
        terminal.wait(timeout=5)
        self.start_gateway()
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(session_id, "must not run")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("unclean", conflict.exception.read().decode())
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(session_id, "must not switch", model="other")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("unclean", conflict.exception.read().decode())
        self.assertEqual(len(list(self.sessions.iterdir())), 1)
        record = json.loads((self.ownership / session_id / "session.json").read_text())
        self.assertEqual(record["status"], "active")
        self.assertFalse((self.sessions / session_id / "stop").exists())

    def test_failed_generation_does_not_mark_session_clean(self):
        self.env["FAKE_MOIRAE_REPLY_FAIL"] = "1"
        terminal, session_id = self.start_terminal()
        terminal.stdin.write("fail\n")
        terminal.stdin.flush()
        _, stderr = terminal.communicate(timeout=10)
        self.assertNotEqual(terminal.returncode, 0)
        self.assertIn("backend failed", stderr)
        record = json.loads((self.ownership / session_id / "session.json").read_text())
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["turns"], 0)

    def test_failed_shutdown_prevents_ordinary_model_replacement(self):
        self.env["FAKE_MOIRAE_SHUTDOWN_FAIL"] = "1"
        self.start_gateway()
        body = {"model": "fake", "messages": [{"role": "user", "content": "first"}]}
        with self.request("/v1/chat/completions", body):
            pass
        body["model"] = "other"
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/v1/chat/completions", body)
        self.assertEqual(error.exception.code, 502)
        self.assertIn("did not shut down cleanly", error.exception.read().decode())
        self.assertEqual(len(list(self.sessions.iterdir())), 1)

    def test_different_sessions_can_have_different_owners(self):
        first, first_id = self.start_terminal()
        second, second_id = self.start_terminal()
        self.assertNotEqual(first_id, second_id)
        for proc in (first, second):
            proc.stdin.write("/quit\n")
            proc.stdin.flush()
            _, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, stderr)

    def test_legacy_without_ownership_is_rejected(self):
        legacy = self.sessions / "0000000000000001"
        legacy.mkdir()
        self.start_gateway()
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(legacy.name, "no")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("legacy sessions", conflict.exception.read().decode())

    def test_model_switch_replays_history_and_replaces_stale_links(self):
        self.start_gateway()
        with self.completion("new", "remember cobalt") as response:
            first = json.load(response)
        sid = first["moirai_session_id"]
        answer = first["choices"][0]["message"]["content"]
        self.assertTrue(self.native("conversation.title", id=sid, title="Cobalt")["ok"])
        with self.completion(sid, "what did I say?", model="other") as response:
            self.assertEqual(json.load(response)["moirai_session_id"], sid)
        current = self.current()
        target_id = current["engine_session_id"]
        self.assertNotEqual(target_id, sid)
        self.assertEqual(current["title"], "Cobalt")
        competing = self.terminal("--resume", sid)
        _, stderr = competing.communicate(input="", timeout=10)
        self.assertNotEqual(competing.returncode, 0)
        self.assertIn("owned by another", stderr)
        self.assertFalse((self.sessions / sid / "backend.sock").exists())
        prompt = (self.sessions / target_id / "log").read_text()
        self.assertIn("remember cobalt", prompt)
        self.assertIn(answer, prompt)
        self.assertIn("what did I say?", prompt)
        with self.completion(sid, "continue", model="fake") as response:
            self.assertEqual(json.load(response)["moirai_session_id"], sid)
        self.release(sid)
        self.assertEqual((self.sessions / sid / "input_modes").read_text(), "raw\n")
        record_path = self.ownership / sid / "conversation.json"
        conversation = json.loads(record_path.read_text())
        self.assertEqual(conversation["title"], "Cobalt")
        self.assertFalse(conversation["pending"])
        self.assertEqual(len(conversation["links"]), 3)
        self.assertEqual([link["revision"] for link in conversation["links"]], [3, 5, 7])
        self.assertEqual([message["role"] for message in conversation["messages"]],
                         ["system", "user", "assistant", "user", "assistant", "user", "assistant"])
        self.assertEqual(stat.S_IMODE(record_path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((record_path.parent / "conversation.lock").stat().st_mode),
                         0o600)

    def replay_into(self, template, marker):
        config = json.loads(self.config.read_text())
        config["models"]["other"] = dict(config["models"]["other"], chat_template=template)
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        with self.completion("new", "remember cobalt") as response:
            first = json.load(response)
        sid = first["moirai_session_id"]
        answer = first["choices"][0]["message"]["content"]
        with self.completion(sid, "what did I say?", model="other") as response:
            self.assertEqual(json.load(response)["moirai_session_id"], sid)
        target = self.current()["engine_session_id"]
        prompt = (self.sessions / target / "log").read_text()
        for text in ("remember cobalt", answer, "what did I say?", marker):
            self.assertIn(text, prompt)
        with self.completion(sid, "and now?", model="fake") as response:
            self.assertEqual(json.load(response)["moirai_session_id"], sid)
        self.release(sid)

    def test_a_conversation_can_move_into_a_mamba_model(self):
        self.replay_into("mamba-codestral-7b", "what did I say?[/INST]")

    def test_a_conversation_can_move_into_an_rwkv_model(self):
        self.replay_into("rwkv7-1.5b-20260805", "User: what did I say?")

    def test_a_conversation_can_move_out_of_a_mamba_model(self):
        config = json.loads(self.config.read_text())
        config["models"]["fake"] = dict(config["models"]["fake"], chat_template="mamba-codestral-7b")
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        with self.completion("new", "remember cobalt") as response:
            sid = json.load(response)["moirai_session_id"]
        record = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertTrue(record["replayable"])
        with self.completion(sid, "what did I say?", model="other") as response:
            self.assertEqual(response.status, 200)
        self.release(sid)

    def test_a_conversation_can_move_to_a_devstral_model(self):
        self.replay_into("devstral-2-123b-instruct-2512", "[INST]what did I say?[/INST]")

    def test_a_conversation_can_move_to_a_granite_h_model(self):
        self.replay_into("granite-4.0-h-small", "<|start_of_role|>user<|end_of_role|>what did I say?")

    def test_a_conversation_can_move_to_a_chatml_without_system_model(self):
        self.replay_into("kanana-2-30b-a3b-instruct", "remember cobalt")

    def test_a_devstral_conversation_can_move_to_a_chatml_model(self):
        config = json.loads(self.config.read_text())
        config["models"]["fake"] = dict(config["models"]["fake"],
                                        chat_template="devstral-2-123b-instruct-2512")
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        with self.completion("new", "remember cobalt") as response:
            sid = json.load(response)["moirai_session_id"]
        record = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertTrue(record["replayable"])
        with self.completion(sid, "what did I say?", model="other") as response:
            self.assertEqual(response.status, 200)
        self.release(sid)

    def switch_after_compaction(self, target_context, retrieval=None, opening="", question="what did I say?",
                                target_template=None):
        """Compacts on a small model, then moves on to one with `target_context` tokens of room."""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        path = self.root / "tokenizer.json"
        tokenizer.save(str(path))

        def compaction(context):
            return {"tokenizer": str(path), "context_tokens": context, "reserve_tokens": 128,
                    "recent_messages": 2, "summary_max_chars": 100000}

        config = json.loads(self.config.read_text())
        config["models"]["fake"] = dict(config["models"]["fake"], compaction=compaction(512))
        options = dict(compaction(target_context), **({"retrieval": retrieval} if retrieval else {}))
        if target_template:  # a model that never compacts a live session is given `transfer` instead
            config["models"]["other"] = dict(config["models"]["other"], chat_template=target_template,
                                             transfer=options)
        else:
            config["models"]["other"] = dict(config["models"]["other"], compaction=options)
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        text = " ".join(["cobalt"] * 150)
        with self.completion("new", opening + text) as response:
            sid = json.load(response)["moirai_session_id"]
        with self.completion(sid, text) as response:
            self.assertEqual(response.status, 200)
        self.assertTrue((self.ownership / sid / "compaction.json").exists(),
                        "the small model had to summarize")
        with self.completion(sid, question, model="other") as response:
            self.assertEqual(response.status, 200)
        target = self.current()["engine_session_id"]
        prompt = (self.sessions / target / "log").read_text()
        self.release(sid)
        return prompt

    def test_proxy_turns_compact_nothing_while_the_opt_out_is_in_effect(self):
        """TODO.md item 1: while post-turn compaction is validated, proxy turns opt out of all compaction, so the
        small model answers in full and no summary is written. This test must start failing when the opt-out is
        lifted: re-enable the skipped tests then."""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        path = self.root / "tokenizer.json"
        tokenizer.save(str(path))
        config = json.loads(self.config.read_text())
        config["models"]["fake"] = dict(config["models"]["fake"], compaction={
            "tokenizer": str(path), "context_tokens": 512, "reserve_tokens": 128,
            "recent_messages": 2, "summary_max_chars": 100000})
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        text = " ".join(["cobalt"] * 150)
        with self.completion("new", text) as response:
            sid = json.load(response)["moirai_session_id"]
        with self.completion(sid, text) as response:
            self.assertEqual(response.status, 200)
        self.assertFalse((self.ownership / sid / "compaction.json").exists(),
                         "proxy turns opt out of compaction while post-turn compaction is validated")
        self.release(sid)

    @SKIP_PROXY_COMPACTION
    def test_a_switch_replays_everything_when_the_new_model_has_room(self):
        prompt = self.switch_after_compaction(100000)
        self.assertTrue(prompt.startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>"), prompt[:200])
        # The fake model echoes its prompt, so its earlier replies hold the long messages too.
        self.assertGreaterEqual(prompt.count("cobalt"), 450, "both long messages were replayed in full")

    @SKIP_PROXY_COMPACTION
    def test_a_switch_with_retrieval_also_carries_the_earlier_message_that_matches_the_question(self):
        prompt = self.switch_after_compaction(
            512, {"model_dir": "unused", "mode": "lexical"},
            opening="My cat is called Biscuit.\n\n", question="What is my cat called?")
        self.assertTrue(prompt.startswith("<|im_start|>system\nEarlier conversation summary"), prompt[:120])
        self.assertIn("Earlier messages that may be relevant to the latest question", prompt)
        self.assertIn("[user]\nMy cat is called Biscuit.", prompt)
        after_excerpts = prompt[prompt.index("Earlier messages that may be relevant"):]
        self.assertIn("[user]\nMy cat is called Biscuit.", after_excerpts)
        self.assertTrue(prompt.rstrip().endswith("What is my cat called?<|im_end|>\n<|im_start|>assistant"),
                        prompt[-100:])

    @SKIP_PROXY_COMPACTION
    def test_a_switch_into_mamba_continues_from_the_summary_and_the_matching_message(self):
        prompt = self.switch_after_compaction(
            512, {"model_dir": "unused", "mode": "lexical"}, opening="My cat is called Biscuit.\n\n",
            question="What is my cat called?", target_template="mamba-codestral-7b")
        self.assertTrue(prompt.startswith("<s>[INST]Earlier conversation summary"), prompt[:80])
        self.assertIn("[user]\nMy cat is called Biscuit.", prompt[prompt.index("may be relevant"):])
        self.assertTrue(prompt.rstrip().endswith("What is my cat called?[/INST]"), prompt[-80:])

    @SKIP_PROXY_COMPACTION
    def test_a_switch_into_mamba_that_fits_replays_the_conversation(self):
        prompt = self.switch_after_compaction(100000, target_template="mamba-codestral-7b")
        self.assertTrue(prompt.startswith("<s>[INST]cobalt cobalt"), prompt[:60])

    def live_turns(self, per_turn):
        """Compacts a conversation on one model, then asks about an early fact in the live session."""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        path = self.root / "tokenizer.json"
        tokenizer.save(str(path))
        self.env["FAKE_MOIRAE_SUMMARY"] = "The user keeps a pet."  # the fake engine answers a summary request with this
        retrieval = {"model_dir": "unused", "mode": "lexical", "per_turn": per_turn}
        config = json.loads(self.config.read_text())
        config["models"]["fake"] = dict(config["models"]["fake"], compaction={
            "tokenizer": str(path), "context_tokens": 1200, "reserve_tokens": 128, "recent_messages": 2,
            "summary_max_chars": 100000, "retrieval": retrieval})
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        filler = " ".join(["cobalt"] * 250)
        with self.completion("new", "My cat is called Biscuit.\n\n" + filler) as response:
            sid = json.load(response)["moirai_session_id"]
        for text in (filler, "short one", "What is my cat called?"):
            with self.completion(sid, text) as response:
                self.assertEqual(response.status, 200)
        self.assertTrue((self.ownership / sid / "compaction.json").exists(), "the conversation was compacted")
        engine = self.current()["engine_session_id"]
        log = (self.sessions / engine / "log").read_text()
        self.release(sid)
        return log

    @SKIP_PROXY_COMPACTION
    def test_a_live_session_gets_the_earlier_message_that_matches_each_question_when_asked_to(self):
        log = self.live_turns(True)
        self.assertIn("Earlier messages that may be relevant to the question below", log, log[-600:])
        last = log[log.rindex("Earlier messages that may be relevant to the question below"):]
        self.assertIn("[user]\nMy cat is called Biscuit.", last)
        self.assertTrue(last.rstrip().endswith("The question:\nWhat is my cat called?"), last[-120:])

    @SKIP_PROXY_COMPACTION
    def test_a_live_session_gets_no_per_turn_excerpts_unless_asked(self):
        self.assertNotIn("below (as they were said", self.live_turns(False))

    @SKIP_PROXY_COMPACTION
    def test_a_switch_without_a_matching_message_carries_no_excerpts(self):
        prompt = self.switch_after_compaction(512, {"model_dir": "unused", "mode": "lexical"},
                                              question="zebra crossing?")
        self.assertNotIn("may be relevant", prompt)

    @SKIP_PROXY_COMPACTION
    def test_a_switch_continues_from_the_summary_when_the_new_model_has_no_room(self):
        prompt = self.switch_after_compaction(512)
        self.assertTrue(prompt.startswith("<|im_start|>system\nEarlier conversation summary"), prompt[:200])
        self.assertTrue(prompt.rstrip().endswith("what did I say?<|im_end|>\n<|im_start|>assistant"),
                        prompt[-120:])

    def test_interrupted_turn_is_not_resumed(self):
        self.env["FAKE_MOIRAE_HOLD_REPLY"] = "1"
        terminal, sid = self.start_terminal()
        terminal.stdin.write("unfinished\n")
        terminal.stdin.flush()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (self.sessions / sid / "waiting").exists():
                break
            time.sleep(0.05)
        else:
            self.fail("generation did not start")
        terminal.kill()
        terminal.wait(timeout=5)
        conversation = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertTrue(conversation["pending"])
        self.assertEqual(conversation["pending_user"], "unfinished")
        self.assertEqual(conversation["messages"], [])
        self.start_gateway()
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(sid, "do not run")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("incomplete turn", conflict.exception.read().decode())

    def test_control_tokens_block_replay_without_stopping_source(self):
        self.env["FAKE_MOIRAE_CONTROL"] = "1"
        self.start_gateway()
        with self.completion("new", "hello") as response:
            sid = json.load(response)["moirai_session_id"]
        record = json.loads((self.ownership / sid / "conversation.json").read_text())
        assistant = record["messages"][-1]
        self.assertEqual(assistant["controls"], ["think"])
        self.assertEqual(assistant["segments"][0], {"type": "control", "value": "think"})
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(sid, "next", model="other")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("control tokens", conflict.exception.read().decode())
        self.assertTrue((self.sessions / sid / "backend.sock").exists())
        with self.completion(sid, "continue") as response:
            self.assertEqual(response.status, 200)
        record = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertEqual(record["messages"][2]["controls"], ["think"])
        self.release(sid)

    def test_unsupported_target_template_does_not_stop_source(self):
        config = json.loads(self.config.read_text())
        config["models"]["other"] = dict(config["models"]["other"],
                                          chat_template="deepseek-v2-lite-chat")
        self.config.write_text(json.dumps(config))
        self.start_gateway()
        with self.completion("new", "hello") as response:
            sid = json.load(response)["moirai_session_id"]
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(sid, "next", model="other")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("supported lossless replay template", conflict.exception.read().decode())
        self.assertTrue((self.sessions / sid / "backend.sock").exists())
        self.release(sid)

    def test_changed_conversation_does_not_reuse_engine_by_length(self):
        terminal, sid = self.start_terminal()
        terminal.stdin.write("first\n/quit\n")
        terminal.stdin.flush()
        _, stderr = terminal.communicate(timeout=10)
        self.assertEqual(terminal.returncode, 0, stderr)
        path = self.ownership / sid / "conversation.json"
        conversation = json.loads(path.read_text())
        conversation["messages"][1]["content"] = "changed"
        path.write_text(json.dumps(conversation))
        self.start_gateway()
        with self.completion(sid, "next") as response:
            self.assertEqual(response.status, 200)
        target_id = self.current()["engine_session_id"]
        self.assertNotEqual(target_id, sid)
        self.assertIn("changed", (self.sessions / target_id / "log").read_text())
        self.release(sid)

    def test_gateway_hands_off_switched_engine_to_terminal(self):
        self.start_gateway()
        with self.completion("new", "first") as response:
            sid = json.load(response)["moirai_session_id"]
        with self.completion(sid, "second", model="other"):
            pass
        engine_id = self.current()["engine_session_id"]
        self.release(sid)
        terminal = self.terminal("--model", "other", "--resume", sid)
        stdout, stderr = terminal.communicate(input="third\n/quit\n", timeout=10)
        self.assertEqual(terminal.returncode, 0, stderr)
        self.assertIn("assistant> echo: third", stdout)
        self.assertEqual((self.sessions / engine_id / "input_modes").read_text(), "raw\nnormal\n")
        record = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertEqual(len(record["links"]), 2)
        self.assertEqual(record["links"][-1]["revision"], len(record["messages"]))

    def test_replay_cut_short_is_not_committed(self):
        terminal, sid = self.start_terminal()
        terminal.stdin.write("first\n/quit\n")
        terminal.stdin.flush()
        _, stderr = terminal.communicate(timeout=10)
        self.assertEqual(terminal.returncode, 0, stderr)
        self.env["FAKE_MOIRAE_REPLY_ETB"] = "1"
        self.start_gateway()
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.completion(sid, "next", model="other")
        self.assertEqual(error.exception.code, 502)
        self.assertIn("exceeded the engine limit", error.exception.read().decode())
        conversation = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertTrue(conversation["pending"])
        self.assertEqual(conversation["pending_user"], "next")
        self.assertEqual(len(conversation["messages"]), 3)
        self.assertEqual(conversation["links"][0]["revision"], 3)
        self.assertIsNone(conversation["links"][1]["revision"])

    def test_incomplete_legacy_history_can_resume_but_not_switch(self):
        sid = "0000000000000001"
        (self.sessions / sid).mkdir()
        sys.path.insert(0, str(ROOT))
        from moirai.ownership import SessionOwnership
        model = json.loads(self.config.read_text())["models"]["fake"]
        owner = SessionOwnership(str(self.ownership), sid, "fake", model,
                                 str(self.sessions), new=True)
        owner.save("clean", 1)
        owner.close()
        terminal = self.terminal("--resume", sid)
        stdout, stderr = terminal.communicate(input="continued\n/quit\n", timeout=10)
        self.assertEqual(terminal.returncode, 0, stderr)
        self.assertIn("assistant> echo: continued", stdout)
        record = json.loads((self.ownership / sid / "conversation.json").read_text())
        self.assertFalse(record["complete"])
        self.start_gateway()
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self.completion(sid, "switch", model="other")
        self.assertEqual(conflict.exception.code, 409)
        self.assertIn("incomplete", conflict.exception.read().decode())


if __name__ == "__main__":
    unittest.main()
