"""The C gateway compacts conversations as the Python gateway does.

Both gateways run the same managed conversation against a fake engine, with a budget small enough that
the second turn outgrows it. They must agree on when to compact, on what the engine is sent (a summary
request, then a fresh session seeded with the summary and the recent messages), on the visible warning,
and on the canonical conversation, which compaction never changes. A synthetic tokenizer built once gives
the Python gateway its Hugging Face JSON and the C gateway its AOT vocabulary, so both count alike.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

try:
    from tokenizers import AddedToken, Tokenizer, models, normalizers
except ImportError:  # optional: see requirements-test.txt
    raise unittest.SkipTest("the tokenizers package is not installed")

from tests.test_parity import C_GATEWAY, FAKE, ROOT, GatewayFixture, _data_url, _png
from tests.test_tool_events import Stream

CONVERTER = ROOT.parent / "ananke" / "tools" / "qwen_export" / "convert_vocab_aot.py"
SPECIAL = ["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"]
SUMMARY = "The user asked about alpha."
WARNING = "[Memory warning: conversation context compacted; canonical history remains unchanged]"


def synthetic_tokenizer(directory):
    """Byte-fallback SentencePiece-style tokens for lowercase text, plus the Granite-H template tokens."""
    alphabet = "\u2581abcdefghijklmnopqrstuvwxyz"
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for byte in range(256):
        vocab[f"<0x{byte:02X}>"] = len(vocab)
    for token in alphabet:
        vocab.setdefault(token, len(vocab))
    tokenizer = Tokenizer(models.BPE(vocab, [], byte_fallback=True, unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in SPECIAL])
    path = Path(directory) / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def native_run(fixture, payload):
    """Runs a compaction test on the native protocol, not the OpenAI proxy that opts out."""
    def message(item):
        copied = dict(item)
        content = copied.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    parts.append({"type": "image", "url": part["image_url"]["url"]
                                  if isinstance(part["image_url"], dict) else part["image_url"]})
                elif part.get("type") == "video_url":
                    parts.append({"type": "video", "url": part["video_url"]["url"]
                                  if isinstance(part["video_url"], dict) else part["video_url"]})
                else:
                    parts.append(part)
            copied["content"] = parts
        return copied

    body = dict(payload)
    messages = [message(item) for item in body.pop("messages")]
    trailing = []
    while messages and messages[-1].get("role") == "tool":
        trailing.append(messages.pop())
    if trailing:
        trailing.reverse()
        request = {"model": body.get("model", "fake"), "input": {
            "role": "tool_results",
            "results": [{"call": item["tool_call_id"], "content": item["content"]}
                        for item in trailing],
        }}
    else:
        request = {"model": body.get("model", "fake"), "input": messages[-1]}
        messages = messages[:-1]
    if messages:
        request["history"] = messages
    if body.get("tools"):
        request["tools"] = [tool["function"] for tool in body["tools"]]
    session = body.get("moirai_session_id")
    if session is not None:
        request["conversation"] = session
    exchange = fixture.stream("turn", **request)
    frames = []
    conversation = None
    try:
        while frame := exchange.frame():
            frames.append(frame)
            if frame.get("event") == "started":
                conversation = frame["conversation"]
            if frame.get("event") in ("end", "error"):
                break
    finally:
        exchange.close()
    terminal = frames[-1]
    text, calls = [], []
    for frame in frames:
        if frame.get("event") == "warning":
            text.append("\n[Memory warning: %s]\n" % frame["message"])
        elif frame.get("event") == "text":
            text.append(frame["text"])
        elif frame.get("event") == "tool_call":
            calls.append({
                "id": frame["id"], "type": "function",
                "function": {"name": frame["name"], "arguments": json.dumps(frame["arguments"])},
            })
    if terminal.get("event") == "error":
        error = terminal["error"]
        status = {"conflict": 409, "conversation_busy": 409, "context_length_exceeded": 400,
                  "invalid_request": 400, "unsupported": 400}.get(error["code"], 502)
        if conversation:
            error["moirai_session_id"] = conversation
        return {"status": status, "body": {"error": error}}
    message = {"role": "assistant", "content": "".join(text)}
    finish = {"length": "length", "tool_calls": "tool_calls"}.get(terminal["finish"], "stop")
    if calls:
        message["tool_calls"] = calls
    body = {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}
    if conversation:
        body["moirai_session_id"] = conversation
    return {"status": 200, "body": body}


class CompactionParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not C_GATEWAY.exists():
            raise unittest.SkipTest("C gateway is not built")
        if not CONVERTER.exists():
            raise unittest.SkipTest("the ananke vocabulary converter is not available")
        cls.directory = tempfile.TemporaryDirectory(prefix="moirai-compaction-")
        root = Path(cls.directory.name)
        cls.tokenizer = synthetic_tokenizer(root)
        cls.vocabulary = root / "vocabulary.bin"
        subprocess.run([sys.executable, str(CONVERTER), "--input", str(cls.tokenizer), "--output",
                        str(cls.vocabulary), "--control-tokens-output", str(root / "tokens.c")],
                       check=True, stdout=subprocess.DEVNULL)
        cls.compaction = {
            "tokenizer": str(cls.tokenizer), "aot_vocabulary": str(cls.vocabulary),
            "context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2, "summary_max_chars": 20000,
        }

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def fixture(self, implementation, trail, compaction=None, template=None, proxy_args=(), mcp=False, **env):
        env.update(FAKE_MOIRAE_TRAIL=str(trail), FAKE_MOIRAE_SUMMARY=env.pop("summary", SUMMARY))
        settings = {key: value for key, value in dict(self.compaction, **(compaction or {})).items()
                    if value is not None}   # None leaves a setting out
        return GatewayFixture(implementation, env, compaction=settings, compaction_template=template,
                              proxy_args=proxy_args, mcp=mcp)

    @staticmethod
    def without_ids(reply):
        """A reply without the session IDs, which differ between any two runs."""
        body = json.loads(json.dumps(reply["body"]))
        body.pop("moirai_session_id", None)
        body.get("error", {}).pop("moirai_session_id", None)
        return {"status": reply["status"], "body": body}

    def test_conversation_compact_forces_a_checkpoint_without_changing_history(self):
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("forced-%s" % implementation)
                fixture = self.fixture(implementation, trail)
                try:
                    session = "new"
                    for text in ("alpha", "beta"):
                        result = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(result["status"], 200, result)
                        session = result["body"]["moirai_session_id"]
                    before = json.loads(
                        (fixture.root / "ownership" / session / "conversation.json").read_text())
                    compacted = fixture.native("conversation.compact", id=session)
                    self.assertEqual(compacted["status"], "compacted")
                    after = json.loads(
                        (fixture.root / "ownership" / session / "conversation.json").read_text())
                    self.assertEqual(after["messages"], before["messages"])
                    self.assertEqual(len(after["links"]), 1)
                    self.assertNotEqual(after["links"][0]["id"], before["links"][0]["id"])
                    self.assertIsNone(after["links"][0]["revision"])
                    self.assertTrue(
                        (fixture.root / "ownership" / session / "compaction.json").is_file())
                finally:
                    fixture.close()

    def test_c_chat_compact_command_forces_compaction_on_both_gateways(self):
        for implementation in ("python", "c"):
            with self.subTest(gateway=implementation):
                trail = Path(self.directory.name) / ("chat-forced-%s" % implementation)
                fixture = self.fixture(implementation, trail)
                try:
                    env = dict(
                        fixture.env, MOIRAI_PATH=str(fixture.root / "chat-client"))
                    done = subprocess.run(
                        [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                         "--model", "granite"],
                        input="alpha\nbeta\n/compact\n/quit\n",
                        capture_output=True, text=True, cwd=ROOT, timeout=120,
                        env=dict(os.environ, **env))
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("conversation compacted", done.stdout)
                    self.assertNotIn("nothing to compact", done.stdout)
                finally:
                    fixture.close()

    def test_c_chat_displays_compaction_reasoning_from_both_gateways(self):
        for implementation in ("python", "c"):
            for hide in (False, True):
                with self.subTest(gateway=implementation, hide=hide):
                    trail = Path(self.directory.name) / (
                        "chat-reasoning-%s-%s" % (implementation, hide))
                    fixture = self.fixture(
                        implementation, trail, compaction_template="qwen3.8-27b",
                        FAKE_MOIRAE_SUMMARY_REASONING="Check verified facts before summarizing.")
                    try:
                        env = dict(
                            fixture.env, MOIRAI_PATH=str(fixture.root / "chat-reasoning"))
                        command = [
                            str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                            "--model", "granite",
                        ]
                        if hide:
                            command.append("--hide-reasoning")
                        done = subprocess.run(
                            command, input="alpha\nbeta\n/compact\n/quit\n",
                            capture_output=True, text=True, cwd=ROOT, timeout=120,
                            env=dict(os.environ, **env))
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertEqual("compacting: reasoning" in done.stdout, not hide)
                        self.assertEqual(
                            "Check verified facts before summarizing." in done.stdout, not hide)
                        self.assertIn("compacting: summary", done.stdout)
                        self.assertIn(SUMMARY, done.stdout)
                        self.assertIn("conversation compacted", done.stdout)
                    finally:
                        fixture.close()

    def test_python_chat_displays_compaction_reasoning_from_both_gateways(self):
        for implementation in ("python", "c"):
            for hide in (False, True):
                with self.subTest(gateway=implementation, hide=hide):
                    trail = Path(self.directory.name) / (
                        "python-chat-reasoning-%s-%s" % (implementation, hide))
                    fixture = self.fixture(
                        implementation, trail, compaction_template="qwen3.8-27b",
                        FAKE_MOIRAE_SUMMARY_REASONING="Check verified facts before summarizing.")
                    try:
                        env = dict(
                            fixture.env, MOIRAI_PATH=str(fixture.root / "python-chat-reasoning"))
                        command = [
                            sys.executable, "-m", "moirai.chat", "--socket", fixture.socket,
                            "--model", "granite",
                        ]
                        if hide:
                            command.append("--hide-reasoning")
                        done = subprocess.run(
                            command, input="alpha\nbeta\n/compact\n/quit\n",
                            capture_output=True, text=True, cwd=ROOT, timeout=120,
                            env=dict(os.environ, **env))
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertEqual("compacting: reasoning" in done.stdout, not hide)
                        self.assertEqual(
                            "Check verified facts before summarizing." in done.stdout, not hide)
                        self.assertIn("compacting: summary", done.stdout)
                        self.assertIn(SUMMARY, done.stdout)
                        self.assertIn("conversation compacted", done.stdout)
                    finally:
                        fixture.close()

    def test_kivi_chat_compact_command_forces_compaction_on_both_gateways(self):
        for implementation in ("python", "c"):
            with self.subTest(gateway=implementation):
                trail = Path(self.directory.name) / ("chat-kivi-%s" % implementation)
                fixture = self.fixture(
                    implementation, trail,
                    compaction_template="granite-4.2-30b-512k-kivi8-g128")
                try:
                    env = dict(
                        fixture.env, MOIRAI_PATH=str(fixture.root / "chat-kivi"))
                    done = subprocess.run(
                        [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                         "--model", "granite"],
                        input="alpha\nbeta\n/compact\n/quit\n",
                        capture_output=True, text=True, cwd=ROOT, timeout=120,
                        env=dict(os.environ, **env))
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("conversation compacted", done.stdout)
                    self.assertNotIn("nothing to compact", done.stdout)
                finally:
                    fixture.close()

    def conversation(self, implementation, turns, compaction=None, template=None, **env):
        """Replies, the engine's prompts and the canonical messages of a managed conversation."""
        trail = Path(self.directory.name) / ("trail-%s-%d" % (implementation, len(list(Path(self.directory.name).iterdir()))))
        fixture = self.fixture(implementation, trail, compaction, template, **env)
        try:
            session, replies = "new", []
            for text in turns:
                result = native_run(fixture, {"model": "granite", "moirai_session_id": session,
                                              "messages": [{"role": "user", "content": text}]})
                replies.append(result)
                if result["status"] == 200:
                    session = result["body"]["moirai_session_id"]
                elif "moirai_session_id" in result["body"].get("error", {}):
                    session = result["body"]["error"]["moirai_session_id"]
            canonical = json.loads((fixture.root / "ownership" / session / "conversation.json").read_text())
            prompts = trail.read_text().split("\n--\n")[:-1] if trail.exists() else []
            return ([self.without_ids(reply) for reply in replies], prompts,
                    [(m["role"], m["content"]) for m in canonical["messages"]])
        finally:
            fixture.close()

    @staticmethod
    def message(topic):
        return ("tell me about " + topic + " in detail ") * 16  # about 480 characters, one token each

    def test_both_gateways_compact_the_same_way(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        python = self.conversation("python", turns)
        c = self.conversation("c", turns)
        replies, prompts, canonical = c
        self.assertEqual(c, python)
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        warned = [WARNING in r["body"]["choices"][0]["message"]["content"] for r in replies]
        self.assertEqual(warned, [False, True, True], "the first turn fits; the next two outgrow the budget")
        # Turn 1; then each compaction is a summary request followed by a session seeded with the summary.
        self.assertEqual(len(prompts), 5, prompts)
        self.assertIn("<earlier_conversation>", prompts[1])
        self.assertIn("tell me about alpha", prompts[1])
        self.assertIn("Earlier conversation summary", prompts[2])
        self.assertIn(SUMMARY, prompts[2])
        self.assertIn("tell me about beta", prompts[2])
        self.assertNotIn("tell me about alpha", prompts[2], "the older turn is replaced by its summary")
        # Compaction does not change the canonical conversation.
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 3)
        self.assertIn("tell me about alpha", canonical[0][1])

    def test_post_turn_checkpoint_resumes_from_summary_recent_messages_and_recall_in_both(self):
        settings = {"context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True,
                    "retrieval": {"mode": "lexical", "limit": 2}}
        turns = [
            "needle " + "alpha " * 40,
            "beta " * 45,
            "needle again",
        ]
        results = [
            self.conversation(
                implementation, turns, settings, template="qwen3.8-27b",
                FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="1024",
                FAKE_MOIRAE_SHORT_REPLY="1")
            for implementation in ("python", "c")
        ]
        self.assertEqual(results[1], results[0])
        replies, prompts, canonical = results[1]
        self.assertEqual([reply["status"] for reply in replies], [200, 200, 200])
        self.assertTrue(any(
            WARNING in reply["body"]["choices"][0]["message"]["content"]
            for reply in replies[1:]))
        summaries = [prompt for prompt in prompts
                     if "Summarize this whole conversation so far" in prompt]
        self.assertTrue(summaries, prompts)
        seeded = next(prompt for prompt in reversed(prompts)
                     if "Earlier conversation summary" in prompt and "needle again" in prompt)
        self.assertIn("Earlier conversation summary", seeded)
        self.assertIn("beta", seeded)
        self.assertIn("needle again", seeded)
        self.assertIn("Earlier messages that may be relevant", seeded)
        self.assertIn("needle alpha", seeded)
        self.assertEqual([role for role, _ in canonical],
                         ["user", "assistant"] * 3)

    def test_extended_granite_compacts_its_live_session_at_half_context(self):
        settings = {"context_tokens": 1024, "reserve_tokens": 128,
                    "recent_messages": 2, "post_turn_fraction": 0.5,
                    "summary_in_session": True}
        for template in ("granite-4.2-30b-512k", "granite-4.2-30b-512k-kivi8-g128"):
            with self.subTest(template=template):
                results = [
                    self.conversation(
                        implementation, ["alpha " * 40, "beta " * 45, "needle again"],
                        settings, template=template,
                        FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="1024",
                        FAKE_MOIRAE_SHORT_REPLY="1")
                    for implementation in ("python", "c")
                ]
                self.assertEqual(results[1], results[0])
                replies, prompts, _canonical = results[1]
                self.assertTrue(any(
                    "Summarize this whole conversation so far" in prompt
                    for prompt in prompts))
                self.assertTrue(any(
                    WARNING in reply["body"]["choices"][0]["message"]["content"]
                    for reply in replies[1:]))

    def test_muse_compacts_at_half_context_in_both_gateways(self):
        settings = {"context_tokens": 8192, "reserve_tokens": 2048,
                    "recent_messages": 2, "post_turn_fraction": 0.5,
                    "summary_in_session": True}
        results = [
            self.conversation(
                implementation, ["alpha " * 150, "beta " * 850, "needle again"],
                settings, template="muse-glimmer-1.5-30b",
                FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="8192",
                FAKE_MOIRAE_SHORT_REPLY="1")
            for implementation in ("python", "c")
        ]
        self.assertEqual(results[1], results[0])
        replies, prompts, canonical = results[1]
        self.assertTrue(any(
            "Summarize this whole conversation so far" in prompt or
            "<earlier_conversation>" in prompt
            for prompt in prompts))
        self.assertTrue(any(
            WARNING in reply["body"]["choices"][0]["message"]["content"]
            for reply in replies[1:]))
        self.assertEqual([role for role, _ in canonical],
                         ["user", "assistant"] * 3)

    def test_a_seeded_summary_keeps_its_live_session_and_repairs_a_stale_engine_in_both(self):
        settings = {"context_tokens": None, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True}
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("seed-reuse-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="20000",
                    FAKE_MOIRAE_SHORT_REPLY="1", FAKE_MOIRAE_CREATE_FAIL_AT="999")
                try:
                    session = "new"

                    def ask(text):
                        nonlocal session
                        result = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(result["status"], 200, result)
                        session = result["body"]["moirai_session_id"]
                        return result

                    ask("needle " + "alpha " * 2000)
                    ask("beta")
                    result = ask("needle again")
                    session = result["body"]["moirai_session_id"]
                    counter = Path(str(fixture.root / "sessions") + ".creates")
                    state_path = fixture.root / "ownership" / session / "compaction.json"
                    conversation_path = fixture.root / "ownership" / session / "conversation.json"
                    state = json.loads(state_path.read_text())
                    link = json.loads(conversation_path.read_text())["links"][-1]["id"]
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertEqual(int(counter.read_text()), 2,
                                     "the checkpoint creates one replacement, not one per seed turn")
                    self.assertEqual(sum("Earlier conversation summary" in prompt for prompt in prompts), 1)
                    self.assertEqual(state["engine"], link)

                    state["engine"] = "DEADBEEFCAFEBABE"
                    state_path.write_text(json.dumps(state))
                    state_path.chmod(0o600)
                    fixture.restart(implementation)
                    before = len(prompts)
                    ask("delta " * 1333)
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    added = prompts[before:]
                    self.assertEqual(len(added), 1, added)
                    self.assertNotIn("Earlier conversation summary", added[0])
                    self.assertNotIn("needle alpha", added[0])
                    state = json.loads(state_path.read_text())
                    link = json.loads(conversation_path.read_text())["links"][-1]["id"]
                    self.assertEqual(state["engine"], link,
                                     "the committed turn repairs the stale saved engine")
                    self.assertEqual(int(counter.read_text()), 2,
                                     "an exact live session remains reusable despite the stale engine ID")

                    ask("continue after stale")
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertNotIn("Earlier conversation summary", prompts[-1])
                    self.assertNotIn("delta", prompts[-1])
                    self.assertEqual(int(counter.read_text()), 2)
                finally:
                    fixture.close()

    def test_openai_proxy_turns_take_checkpoint_compaction_in_both(self):
        """The interim opt-out is lifted: a managed proxy conversation that crosses the post-turn
        checkpoint is compacted, as the native one of
        test_post_turn_checkpoint_resumes_from_summary_recent_messages_and_recall_in_both."""
        settings = {"context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True}
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("proxy-checkpoint-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="1024",
                    FAKE_MOIRAE_SHORT_REPLY="1", proxy_args=("--stateless", "managed"))
                try:
                    transcript, replies = [], []
                    for text in ("alpha " * 40, "beta " * 40, "gamma " * 40):
                        transcript.append({"role": "user", "content": text})
                        reply = fixture.run({
                            "model": "granite", "messages": transcript})
                        self.assertEqual(reply["status"], 200, reply)
                        replies.append(reply)
                        transcript.append(reply["body"]["choices"][0]["message"])
                    self.assertTrue(any(
                        WARNING in reply["body"]["choices"][0]["message"]["content"]
                        for reply in replies),
                        "the turn after a checkpoint is seeded from the summary")
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertTrue(any(
                        "Summarize this whole conversation so far" in prompt
                        for prompt in prompts), prompts)
                    self.assertTrue(any(
                        "Earlier conversation summary" in prompt and "gamma " * 39 in prompt
                        for prompt in prompts), prompts)
                finally:
                    fixture.close()

    def test_client_tool_boundary_is_finished_before_checkpoint_and_resume_recall_in_both(self):
        settings = {"context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True,
                    "retrieval": {"mode": "lexical", "limit": 2}}
        tools = [{"type": "function", "function": {
            "name": "read_file",
            "description": "Read one file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}},
                          "required": ["path"]},
        }}]
        calls = json.dumps([
            '<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>'
        ])
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("checkpoint-tools-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_QWEN_CALLS=calls,
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="1024",
                    FAKE_MOIRAE_SHORT_REPLY="1",
                    MOIRAI_LIFECYCLE_FAKE_HISTORY="1")
                try:
                    first = native_run(fixture, {
                        "model": "granite", "moirai_session_id": "new", "tools": tools,
                        "messages": [{"role": "user", "content": "needle " + "alpha " * 45}],
                    })
                    self.assertEqual(first["status"], 200, first)
                    self.assertEqual(first["body"]["choices"][0]["finish_reason"], "tool_calls")
                    self.assertFalse(any("Summarize this whole conversation" in prompt
                                         for prompt in trail.read_text().split("\n--\n")[:-1]),
                                     "a conversation waiting for tool results is not compacted")
                    session = first["body"]["moirai_session_id"]
                    call = first["body"]["choices"][0]["message"]["tool_calls"][0]
                    second = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "tool", "tool_call_id": call["id"], "content": "README"}],
                    })
                    self.assertEqual(second["status"], 200, second)
                    third = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "user", "content": "needle again"}],
                    })
                    self.assertEqual(third["status"], 200, third)
                    seeded = next(
                        prompt for prompt in trail.read_text().split("\n--\n")[:-1]
                        if "Earlier conversation summary" in prompt and "needle again" in prompt)
                    self.assertIn('"name": "read_file"', seeded)
                    self.assertIn("Earlier messages that may be relevant", seeded)
                    self.assertIn("needle alpha", seeded)
                finally:
                    fixture.close()

    def test_pending_client_tools_defer_checkpoint_until_the_result_when_room_remains_in_both(self):
        settings = {
            "context_tokens": 65536, "reserve_tokens": 128, "recent_messages": 2,
            "post_turn_fraction": 0.5, "summary_in_session": True,
            "summary_max_chars": 512, "summary_chunk_chars": 1024,
        }
        tools = [{"type": "function", "function": {
            "name": "read_file",
            "description": "Read one file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}},
                           "required": ["path"]},
        }}]
        calls = json.dumps([
            '<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>'
        ])
        prior = ["old " + "a" * 7400 for _ in range(3)]
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("deferred-tools-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_QWEN_CALLS=calls,
                    FAKE_MOIRAE_QWEN_TRIGGER="make the call",
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="65536",
                    FAKE_MOIRAE_SHORT_REPLY="1")
                try:
                    session = "new"
                    for text in prior:
                        reply = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session, "tools": tools,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(reply["status"], 200, reply)
                        session = reply["body"]["moirai_session_id"]
                    call_reply = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "user", "content": "make the call " + "b" * 9500}],
                    })
                    self.assertEqual(call_reply["status"], 200, call_reply)
                    self.assertEqual(
                        call_reply["body"]["choices"][0]["finish_reason"], "tool_calls")
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertFalse(
                        any("Summarize this whole conversation" in prompt
                            for prompt in prompts),
                        "a pending call with enough room is returned to the client first")
                    self.assertFalse(
                        any("<earlier_conversation>" in prompt for prompt in prompts),
                        "the pending call does not trigger temporary-session summaries")

                    call = call_reply["body"]["choices"][0]["message"]["tool_calls"][0]
                    continuation = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "tool", "tool_call_id": call["id"],
                                      "content": "README"}],
                    })
                    self.assertEqual(continuation["status"], 200, continuation)
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    live = [prompt for prompt in prompts
                            if "Summarize this whole conversation" in prompt]
                    self.assertEqual(len(live), 1,
                                     "the completed tool round is compacted in the live session")
                    self.assertFalse(
                        any("<earlier_conversation>" in prompt for prompt in prompts),
                        "safe continuation never needs temporary summary sessions")
                    self.assertIn(
                        WARNING, continuation["body"]["choices"][0]["message"]["content"])
                finally:
                    fixture.close()

    def test_pending_client_tools_still_compact_before_an_unsafe_result_in_both(self):
        settings = {
            "context_tokens": 65536, "reserve_tokens": 128, "recent_messages": 2,
            "post_turn_fraction": 0.5, "summary_in_session": True,
            "summary_max_chars": 12000, "summary_chunk_chars": 12000,
        }
        tools = [{"type": "function", "function": {
            "name": "read_file",
            "description": "Read one file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}},
                           "required": ["path"]},
        }}]
        calls = json.dumps([
            '<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>'
        ])
        prior = ["old " + "a" * 7400 for _ in range(3)]
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("unsafe-tools-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_QWEN_CALLS=calls,
                    FAKE_MOIRAE_QWEN_TRIGGER="make the call",
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="65536",
                    FAKE_MOIRAE_SHORT_REPLY="1")
                try:
                    session = "new"
                    for text in prior:
                        reply = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session, "tools": tools,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(reply["status"], 200, reply)
                        session = reply["body"]["moirai_session_id"]
                    call_reply = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "user", "content": "make the call " + "b" * 9500}],
                    })
                    self.assertEqual(call_reply["status"], 200, call_reply)
                    self.assertEqual(
                        call_reply["body"]["choices"][0]["finish_reason"], "tool_calls")
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertTrue(
                        any("<earlier_conversation>" in prompt for prompt in prompts),
                        "insufficient post-generation room keeps the temporary-session fallback")
                    self.assertFalse(
                        any("Summarize this whole conversation" in prompt
                            for prompt in prompts),
                        "the pending tool boundary is not mutated to summarize in place")
                finally:
                    fixture.close()

    def test_native_chat_shows_compaction_progress(self):
        settings = {
            "context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2,
            "post_turn_fraction": 0.5, "summary_in_session": True,
        }
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("chat-progress-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="1024",
                    FAKE_MOIRAE_SHORT_REPLY="1")
                try:
                    process = subprocess.run(
                        [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                         "--model", "granite"],
                        input=self.message("alpha") + "\n" +
                              self.message("beta") + "\n/quit\n",
                        capture_output=True, text=True, cwd=ROOT, timeout=60)
                    self.assertEqual((process.returncode, process.stderr), (0, ""))
                    self.assertIn("[compacting: the model is summarizing the conversation]",
                                  process.stdout)
                    self.assertIn("[compacting: starting a new session]", process.stdout)
                    self.assertIn("[compacting: done", process.stdout)
                finally:
                    fixture.close()

    def test_granite_internal_tool_replays_at_the_boundary_before_its_continuation_in_both(self):
        settings = {"context_tokens": 6000, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True}
        call = ("<function=local/echo>\n<parameter=text>\nhello\n</parameter>\n"
                "</function>")
        results = {}
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("granite-internal-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="granite-4.2-30b-512k",
                    mcp=True, FAKE_MOIRAE_QWEN_CALLS=json.dumps([call]),
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="6000",
                    FAKE_MOIRAE_SHORT_REPLY="1")
                try:
                    session = "new"
                    replies = []
                    for text in ("alpha " * 100, "beta " * 240):
                        reply = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(reply["status"], 200, reply)
                        replies.append(reply)
                        session = reply["body"]["moirai_session_id"]
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    summary = next(i for i, prompt in enumerate(prompts)
                                   if "<earlier_conversation>" in prompt)
                    seeded = next(i for i, prompt in enumerate(prompts)
                                  if "Earlier conversation summary" in prompt)
                    self.assertGreaterEqual(summary, 3)
                    self.assertEqual(seeded, summary + 1)
                    self.assertIn("<function=local/echo>", prompts[seeded])
                    self.assertIn("<tool_response>", prompts[seeded])
                    self.assertIn(WARNING, replies[-1]["body"]["choices"][0]["message"]["content"])
                    results[implementation] = (
                        prompts, replies[-1]["body"]["choices"][0]["message"]["content"])
                finally:
                    fixture.close()
        self.assertEqual(results["c"], results["python"])

    def test_granite_client_call_checkpoints_pending_state_and_resumes_in_both(self):
        settings = {"context_tokens": 6000, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True}
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read one file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}}, "required": ["path"]},
        }}]
        calls = json.dumps([
            "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
        ])
        results = {}
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("granite-client-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="granite-4.2-30b-512k",
                    FAKE_MOIRAE_QWEN_CALLS=calls, FAKE_MOIRAE_TRACK_USAGE="1",
                    FAKE_MOIRAE_CONTEXT_LIMIT="6000", FAKE_MOIRAE_SHORT_REPLY="1")
                try:
                    first = native_run(fixture, {
                        "model": "granite", "moirai_session_id": "new", "tools": tools,
                        "messages": [{"role": "user", "content": "alpha " * 100}],
                    })
                    self.assertEqual(first["status"], 200, first)
                    session = first["body"]["moirai_session_id"]
                    first_call = first["body"]["choices"][0]["message"]["tool_calls"][0]
                    first_result = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "tool", "tool_call_id": first_call["id"],
                                     "content": "README"}],
                    })
                    self.assertEqual(first_result["status"], 200, first_result)
                    self.assertFalse(any("<earlier_conversation>" in prompt
                                         for prompt in trail.read_text().split("\n--\n")[:-1]),
                                     "the first call round remains below the checkpoint")

                    second = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "user", "content": "beta " * 240}],
                    })
                    self.assertEqual(second["status"], 200, second)
                    second_call = second["body"]["choices"][0]["message"]["tool_calls"][0]
                    self.assertIn(
                        WARNING, second["body"]["choices"][0]["message"]["content"])
                    pending_prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertTrue(any("<earlier_conversation>" in prompt
                                        for prompt in pending_prompts))
                    self.assertFalse(any("Summarize this whole conversation so far" in prompt
                                         for prompt in pending_prompts),
                                     "a pending call is summarized outside the awaiting session")

                    resumed = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session, "tools": tools,
                        "messages": [{"role": "tool", "tool_call_id": second_call["id"],
                                     "content": "README2"}],
                    })
                    self.assertEqual(resumed["status"], 200, resumed)
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    seeded = next(prompt for prompt in reversed(prompts)
                                  if "Earlier conversation summary" in prompt)
                    self.assertIn("<function=read_file>", seeded)
                    self.assertIn("README2", seeded)
                    results[implementation] = prompts
                finally:
                    fixture.close()
        self.assertEqual(results["c"], results["python"])

    def test_granite_reasoning_compaction_waits_for_the_completed_reply_in_both(self):
        settings = {"context_tokens": 2500, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True}
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("granite-reasoning-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="granite-4.2-30b-512k",
                    FAKE_MOIRAE_REASONING_STAGE="1", FAKE_MOIRAE_TRACK_USAGE="1",
                    FAKE_MOIRAE_CONTEXT_LIMIT="2500")
                try:
                    session = "new"
                    for turn, text in enumerate(("alpha " * 100, "beta " * 240)):
                        for marker in (fixture.root / "sessions").glob("*/reasoning_*"):
                            marker.unlink()
                        output = []
                        request = threading.Thread(
                            target=lambda: output.append(native_run(fixture, {
                                "model": "granite", "moirai_session_id": session,
                                "messages": [{"role": "user", "content": text}],
                            })), daemon=True)
                        request.start()
                        deadline = time.monotonic() + 10
                        waiting = []
                        while not waiting and time.monotonic() < deadline:
                            waiting = list((fixture.root / "sessions").glob(
                                "*/reasoning_waiting"))
                            if not waiting:
                                time.sleep(0.02)
                        self.assertTrue(waiting, "the fake model did not pause in reasoning")
                        before = trail.read_text().split("\n--\n")[:-1] if trail.exists() else []
                        if turn:
                            self.assertFalse(any(
                                "Summarize this whole conversation so far" in prompt
                                for prompt in before), "a streamed reasoning marker is not a safe checkpoint")
                        waiting[0].with_name("reasoning_release").touch()
                        request.join(timeout=15)
                        self.assertFalse(request.is_alive())
                        reply = output[0]
                        self.assertEqual(reply["status"], 200, reply)
                        session = reply["body"]["moirai_session_id"]
                    self.assertIn(
                        WARNING, reply["body"]["choices"][0]["message"]["content"])
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    self.assertTrue(any(
                        "Summarize this whole conversation so far" in prompt
                        for prompt in prompts))
                finally:
                    fixture.close()

    def test_post_turn_checkpoint_survives_gateway_restart_in_both(self):
        settings = {"context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2,
                    "post_turn_fraction": 0.5, "summary_in_session": True,
                    "retrieval": {"mode": "lexical", "limit": 2}}
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("checkpoint-restart-" + implementation)
                fixture = self.fixture(
                    implementation, trail, settings, template="qwen3.8-27b",
                    FAKE_MOIRAE_TRACK_USAGE="1", FAKE_MOIRAE_CONTEXT_LIMIT="1024",
                    FAKE_MOIRAE_SHORT_REPLY="1")
                try:
                    session = "new"
                    for text in ("needle " + "alpha " * 40, "beta " * 45):
                        result = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(result["status"], 200, result)
                        session = result["body"]["moirai_session_id"]
                    state_path = fixture.root / "ownership" / session / "compaction.json"
                    self.assertTrue(state_path.is_file())
                    fixture.restart(implementation)
                    resumed = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session,
                        "messages": [{"role": "user", "content": "needle after restart"}],
                    })
                    self.assertEqual(resumed["status"], 200, resumed)
                    seeded = next(
                        prompt for prompt in trail.read_text().split("\n--\n")[:-1]
                        if "Earlier conversation summary" in prompt
                        and "needle after restart" in prompt)
                    self.assertIn("needle alpha", seeded)
                finally:
                    fixture.close()

    def test_a_picture_costs_its_tokens_and_is_a_placeholder_in_the_summary_in_both(self):
        """The summarizer cannot see a picture, so it is told there was one; the window is charged for it."""
        picture = _data_url(_png(32, 32, (9, 99, 199)))
        first = [{"type": "image_url", "image_url": {"url": picture}},
                 {"type": "text", "text": "here is my picture " + self.message("alpha")}]
        turns = [first, self.message("beta"), self.message("gamma")]
        settings = {"context_tokens": 2600}
        python = self.conversation("python", turns, settings, template="qwen3.8-27b")
        c = self.conversation("c", turns, settings, template="qwen3.8-27b")
        self.assertEqual(c, python)
        replies, prompts, canonical = c
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        summary_requests = [prompt for prompt in prompts if "<earlier_conversation>" in prompt]
        self.assertTrue(summary_requests, prompts)
        for request in summary_requests:
            self.assertIn("[picture]", request)
            self.assertNotIn("\ue002", request)
        self.assertIn("\ue002", canonical[0][1])  # the record holds the marker, not the bytes

    def test_a_video_costs_its_tokens_and_is_a_placeholder_in_the_summary_in_both(self):
        """The summarizer cannot see a video either; the window is charged for a typical clip."""
        from tests.test_parity import _mp4, _video_url

        first = [{"type": "video_url", "video_url": {"url": _video_url(_mp4(3))}},
                 {"type": "text", "text": "here is my clip " + self.message("alpha")}]
        turns = [first, self.message("beta"), self.message("gamma")]
        settings = {"context_tokens": 9400}
        python = self.conversation("python", turns, settings, template="qwen3.8-27b")
        c = self.conversation("c", turns, settings, template="qwen3.8-27b")
        self.assertEqual(c, python)
        replies, prompts, canonical = c
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        summary_requests = [prompt for prompt in prompts if "<earlier_conversation>" in prompt]
        self.assertTrue(summary_requests, prompts)
        for request in summary_requests:
            self.assertIn("[video]", request)
            self.assertNotIn("\ue002", request)
        self.assertIn("\ue002v", canonical[0][1])  # the record holds the marker, not the bytes

    def smallest_message_over_budget(self, implementation):
        """The shortest first message that is over the budget (a one-message conversation cannot be compacted)."""
        low, high = 100, 1100  # characters: one fits, the other does not
        while high - low > 1:
            middle = (low + high) // 2
            fixture = self.fixture(implementation, Path(self.directory.name) / ("probe-%s-%d" % (implementation, middle)))
            try:
                status = native_run(fixture, {"model": "granite", "moirai_session_id": "new",
                                              "messages": [{"role": "user", "content": "a" * middle}]})["status"]
            finally:
                fixture.close()
            low, high = (middle, high) if status == 200 else (low, middle)
        return high

    def test_c_counts_the_prompt_its_frontend_would_tokenize(self):
        """Hugging Face splits a string at its special tokens and normalizes each piece alone, which is how
        the engine's frontend (and the C gateway) tokenize a prompt's text segments, and each control token
        is one token. So the two gateways count a prompt identically and reach the budget at the same length."""
        python = self.smallest_message_over_budget("python")
        c = self.smallest_message_over_budget("c")
        self.assertEqual(c, python)

    def test_qwen3_5_compacts_the_same_way_in_both_and_its_summary_thinks(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        python = self.conversation("python", turns, template="qwen3.8-27b")
        c = self.conversation("c", turns, template="qwen3.8-27b")
        self.assertEqual(c, python)
        replies, prompts, canonical = c
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        self.assertEqual(len(prompts), 5, prompts)
        # Both the summary request and the turn it seeds leave the model a <think> block to fill.
        self.assertTrue(prompts[1].endswith("<|im_start|>assistant\n<think>\n"), prompts[1])
        self.assertIn("<|im_start|>system\n", prompts[2])
        self.assertIn(SUMMARY, prompts[2])
        self.assertTrue(prompts[2].endswith("<|im_start|>assistant\n<think>\n"), prompts[2])
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 3)

    def test_a_live_session_summarizes_itself_in_both(self):
        """With summary_in_session a Qwen3.8 session that holds the conversation is asked to summarize it: the
        compaction is that one reply, and no temporary session reads the conversation again."""
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        settings = {"context_tokens": 2600, "summary_in_session": True}
        python = self.conversation("python", turns, settings, template="qwen3.8-27b")
        c = self.conversation("c", turns, settings, template="qwen3.8-27b")
        self.assertEqual(c, python)
        replies, prompts, canonical = c
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        warned = [WARNING in r["body"]["choices"][0]["message"]["content"] for r in replies]
        self.assertTrue(any(warned) and not warned[0], warned)
        asked = [prompt for prompt in prompts if "Summarize this whole conversation so far" in prompt]
        self.assertEqual(len(asked), sum(warned), "each compaction is one request to the live session")
        self.assertFalse(any("<earlier_conversation>" in prompt for prompt in prompts))
        # It continues the live session: the open turn is closed, and the summary leaves reasoning open.
        self.assertTrue(asked[0].startswith("<|im_end|>\n<|im_start|>user\nStop here"), asked[0])
        self.assertTrue(asked[0].endswith("<|im_start|>assistant\n<think>\n"), asked[0])
        seeded = [prompt for prompt in prompts if SUMMARY in prompt and prompt not in asked]
        self.assertEqual(len(seeded), sum(warned))
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 3)

    def test_a_live_session_that_answers_with_a_tool_call_is_summarized_in_runs_instead_in_both(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        settings = {"context_tokens": 2600, "summary_in_session": True}
        results = [self.conversation(implementation, turns, settings, template="qwen3.8-27b",
                                     FAKE_MOIRAE_SUMMARY_CALL="1") for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        replies, prompts, canonical = results[1]
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        self.assertTrue(any(WARNING in r["body"]["choices"][0]["message"]["content"] for r in replies))
        self.assertTrue(any("<earlier_conversation>" in prompt for prompt in prompts), "the runs took over")
        self.assertTrue(any(SUMMARY in prompt for prompt in prompts))
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 3)

    def test_a_template_that_cannot_continue_a_live_session_summarizes_in_runs_in_both(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        plain = self.conversation("python", turns)
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                self.assertEqual(self.conversation(implementation, turns, {"summary_in_session": True}), plain)

    def progress(self, implementation, turns, compaction=None, template=None, **env):
        """What a client hears while a streamed conversation compacts: the `progress` frames of each turn's stream
        and the `compaction_progress` events of the conversation, each as (phase, mode, part, parts), a repeat of
        the same one dropped (a summary being written reports its pieces, as often as once a second)."""
        trail = Path(self.directory.name) / ("progress-%s-%d" % (implementation, len(list(Path(self.directory.name).iterdir()))))
        fixture = self.fixture(implementation, trail, compaction, template, **env)
        events, comments, stream, session = [], [], None, "new"
        try:
            for text in turns:
                exchange = fixture.stream("turn", conversation=session, model="granite",
                                          input={"role": "user", "content": text})
                frames = []
                try:
                    while exchange.wait(60):
                        frame = exchange.frame()
                        if frame is None or frame["event"] in ("end", "error"):
                            break
                        if frame["event"] == "started":
                            session = frame["conversation"]
                            if stream is None:
                                stream = Stream(fixture, session)
                        elif frame["event"] == "progress":
                            frames.append(frame)
                finally:
                    exchange.close()
                comments.append(frames)
            compacted = sum(1 for turn in comments if turn)
            deadline = time.time() + 20
            while time.time() < deadline:
                events = [data for name, data in stream.wait_for(1, 1) if data.get("type") == "compaction_progress"]
                if sum(1 for event in events if event["phase"] in ("done", "failed")) >= compacted:
                    break
            stream.close()
            raw = [fields for turn in comments for fields in turn]
            return self.collapsed(events), self.collapsed(raw), events, raw
        finally:
            fixture.close()

    @staticmethod
    def collapsed(items):
        shapes = []
        for item in items:
            shape = (item["phase"], item["mode"], item["part"], item["parts"])
            if not shapes or shapes[-1] != shape:
                shapes.append(shape)
        return shapes

    def test_a_compaction_reports_its_progress_to_the_stream_and_the_events_in_both(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        results = [self.progress(implementation, turns) for implementation in ("python", "c")]
        events, comments, detailed, raw = results[1]
        self.assertEqual(events, comments, "the stream hears what the event stream does")
        self.assertEqual(results[1][:2], results[0][:2])
        # Each of the two compactions: a summary (one run), then the new session, then it reads, then it replies.
        one = [("summarizing", "runs", 1, 1), ("starting", "runs", 1, 1), ("reading", "runs", 1, 1),
               ("done", "runs", 1, 1)]
        self.assertEqual(events, one + one)
        for item in detailed + raw:
            self.assertIn("seconds", item)
            self.assertEqual("tokens" in item, item["phase"] == "summarizing", item)

    def test_a_live_session_that_summarizes_itself_reports_it_in_both(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        settings = {"context_tokens": 2600, "summary_in_session": True}
        results = [self.progress(implementation, turns, settings, template="qwen3.8-27b")
                   for implementation in ("python", "c")]
        self.assertEqual(results[1][:2], results[0][:2])
        self.assertEqual(results[1][0], results[1][1])
        self.assertEqual(results[1][0][0], ("summarizing", "session", 1, 1))
        self.assertEqual([phase for phase, *_ in results[1][0][:4]], ["summarizing", "starting", "reading", "done"])

    def test_a_long_prefix_reports_each_run_in_both(self):
        turns = ["note %d: " % number + "lorem ipsum dolor " * 6 for number in range(12)]
        results = [self.progress(implementation, turns, {"summary_max_chars": 512}) for implementation in ("python", "c")]
        self.assertEqual(results[1][:2], results[0][:2])
        events = results[1][0]
        self.assertEqual(events, results[1][1])
        parts = [shape[2] for shape in events if shape[0] == "summarizing"]
        runs = events[0][3]
        self.assertGreater(runs, 1, "the first compaction took more than one run")
        self.assertEqual(parts[:runs], list(range(1, runs + 1)), "each run is reported, in order")
        self.assertTrue(all(shape[3] == runs for shape in events[:runs + 3]))

    def test_a_compaction_that_fails_says_so_in_both(self):
        turns = [self.message("alpha"), self.message("beta")]
        results = [self.progress(implementation, turns, FAKE_MOIRAE_SUMMARY_FAIL="1") for implementation in ("python", "c")]
        self.assertEqual(results[1][:2], results[0][:2])
        self.assertEqual(results[1][0], [("summarizing", "runs", 1, 1), ("failed", "runs", 1, 1)])

    def test_a_session_the_engine_filled_is_compacted_though_the_estimate_fits(self):
        """A reply cut off by the end of the context leaves the engine's session full, and it refuses the
        next prompt. The gateways read that from the session metadata and compact instead of failing."""
        turns = ["alpha " * 20, "beta"]
        python = self.conversation("python", turns, FAKE_MOIRAE_FULL_AFTER="50")
        c = self.conversation("c", turns, FAKE_MOIRAE_FULL_AFTER="50")
        self.assertEqual(c, python)
        replies, prompts, canonical = c
        self.assertEqual([r["status"] for r in replies], [200, 200])
        self.assertEqual([WARNING in r["body"]["choices"][0]["message"]["content"] for r in replies],
                         [False, True])
        self.assertEqual(len(prompts), 3, prompts)  # turn 1, the summary request, the seeded session
        self.assertIn(SUMMARY, prompts[2])
        self.assertIn("beta", prompts[2])
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 2)

    def test_without_context_tokens_the_engines_own_limit_is_the_context_in_both(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        explicit = self.conversation("python", turns)
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                auto = self.conversation(implementation, turns, {"context_tokens": None},
                                         FAKE_MOIRAE_CONTEXT_LIMIT="1024")
                self.assertEqual(auto, explicit, "the engine's 1024 is the context the explicit setting names")
                self.assertEqual([WARNING in r["body"]["choices"][0]["message"]["content"] for r in auto[0]],
                                 [False, True, True])
                # An engine that does not say its limit leaves nothing to judge by.
                unknown = self.conversation(implementation, turns, {"context_tokens": None})
                self.assertFalse(any(WARNING in r["body"]["choices"][0]["message"]["content"] for r in unknown[0]))
                self.assertEqual(len(unknown[1]), 3)

    def test_a_larger_summary_request_means_fewer_requests_in_both(self):
        turns = ["note %d: " % number + "lorem ipsum dolor " * 26 for number in range(30)]
        settings = {"context_tokens": 20000, "summary_max_chars": 2000}
        results = {}
        for chunk in (None, 8000):
            pair = [self.conversation(implementation, turns, dict(settings, summary_chunk_chars=chunk))
                    for implementation in ("python", "c")]
            self.assertEqual(pair[1], pair[0])
            self.assertEqual([r["status"] for r in pair[1][0]], [200] * 30)
            results[chunk] = [prompt for prompt in pair[1][1] if "<earlier_conversation>" in prompt]
        self.assertTrue(results[None] and results[8000])
        self.assertLess(len(results[8000]), len(results[None]))
        self.assertGreater(max(len(prompt) for prompt in results[8000]), 2000 + 800, "a request takes more than one summary's worth")
        self.assertLess(max(len(prompt) for prompt in results[8000]), 8000 + 2000 + 800)

    def test_a_default_for_managed_conversations_leaves_other_requests_alone_in_both(self):
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        plain = self.conversation("python", turns)
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                self.assertEqual(self.conversation(implementation, turns, {"managed_only": True}), plain)
                fixture = self.fixture(implementation, Path(self.directory.name) / ("managed-only-" + implementation),
                                       {"managed_only": True})
                try:
                    result = native_run(fixture, {
                        "model": "granite", "messages": [{"role": "user", "content": "hello"}]})
                    self.assertEqual(result["status"], 200)
                finally:
                    fixture.close()

    def test_a_message_longer_than_the_tokenizer_takes_at_once_is_counted_in_pieces_in_both(self):
        """The C gateway counts a long message in pieces of a bounded size; a piece a few bytes over what its tokenizer
        takes made it refuse the turn ("compaction could not count the tokens"), for any message over 32 KB."""
        # 42,000 characters, a space at every odd one: the first piece would end at exactly 32,768 bytes
        turns = ["a " * 21000, "and about beta"]
        settings = {"context_tokens": 200000}
        python = self.conversation("python", turns, settings)
        c = self.conversation("c", turns, settings)
        self.assertEqual(c, python)
        self.assertEqual([r["status"] for r in c[0]], [200, 200])
        self.assertFalse(any(WARNING in r["body"]["choices"][0]["message"]["content"] for r in c[0]))

    def test_a_conversation_that_fits_is_not_compacted(self):
        turns = ["alpha", "beta"]
        python = self.conversation("python", turns)
        c = self.conversation("c", turns)
        self.assertEqual(c, python)
        self.assertFalse(any(WARNING in r["body"]["choices"][0]["message"]["content"] for r in c[0]))
        self.assertEqual(len(c[1]), 2)

    def test_a_summary_that_is_too_large_is_an_error_in_both(self):
        turns = [self.message("alpha"), self.message("beta")]
        results = [self.conversation(implementation, turns, compaction={"summary_max_chars": 2000},
                                     summary="word " * 480) for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        replies, _, canonical = results[1]
        self.assertEqual([r["status"] for r in replies], [200, 502])
        self.assertIn(
            "compaction summary is too large: 2399 characters (limit 2000)",
            json.dumps(replies[1]["body"]))
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"])  # the failed turn changed nothing

    def test_muse_live_summary_allows_reasoning_but_saves_only_the_answer_in_both(self):
        outcomes = []
        summary = SUMMARY + " Detail " * 2200
        for implementation in ("python", "c"):
            trail = Path(self.directory.name) / ("muse-summary-%s" % implementation)
            fixture = self.fixture(
                implementation, trail,
                {"context_tokens": 100000, "summary_max_chars": None, "summary_in_session": True},
                "muse-glimmer-1.5-30b",
                summary=summary,
                FAKE_MOIRAE_SUMMARY_REASONING="private analysis " * 200)
            try:
                session = "new"
                for text in ("alpha", "beta"):
                    reply = native_run(fixture, {
                        "model": "granite", "moirai_session_id": session,
                        "messages": [{"role": "user", "content": text}],
                    })
                    self.assertEqual(reply["status"], 200, reply)
                    session = reply["body"]["moirai_session_id"]
                stream = Stream(fixture, session)
                self.assertTrue(stream.subscribed, (implementation, stream.first))
                result = fixture.native("conversation.compact", id=session)
                self.assertEqual(result["status"], "compacted", result)
                reasoning = stream.wait_for_type("reasoning")
                self.assertTrue(reasoning, (implementation, stream.events))
                self.assertTrue(all(event["purpose"] == "compaction"
                                    for _, event in reasoning))
                self.assertIn("private analysis", "".join(event["text"] for _, event in reasoning))
                final = stream.wait_for_type("text")
                self.assertTrue(final, (implementation, stream.events))
                self.assertEqual("".join(event["text"] for _, event in final).strip(), summary.strip())
                self.assertTrue(all(event["purpose"] == "compaction"
                                    for _, event in final))
                state = json.loads(
                    (fixture.root / "ownership" / session / "compaction.json").read_text())
                prompts = trail.read_text().split("\n--\n")[:-1]
                self.assertTrue(any(
                    "Summarize this whole conversation so far" in prompt for prompt in prompts), prompts)
                self.assertFalse(any("<earlier_conversation>" in prompt for prompt in prompts), prompts)
                self.assertEqual(state["summary"], summary.strip())
                self.assertNotIn("private analysis", state["summary"])
                outcomes.append((prompts, state["summary"]))
            finally:
                if "stream" in locals():
                    stream.close()
                    del stream
                fixture.close()
        self.assertEqual(outcomes[1], outcomes[0])

    def test_qwen_compaction_requests_reasoning_and_streams_it_before_completion_in_both(self):
        reasoning = "Check the verified goal and unresolved work before the summary."
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("qwen-summary-%s" % implementation)
                fixture = self.fixture(
                    implementation, trail,
                    {"context_tokens": 100000, "summary_max_chars": None,
                     "summary_in_session": True},
                    "qwen3.8-27b", summary=SUMMARY,
                    FAKE_MOIRAE_SUMMARY_REASONING=reasoning,
                    FAKE_MOIRAE_SUMMARY_REASONING_STAGE="1")
                try:
                    session = "new"
                    for text in ("alpha", "beta"):
                        reply = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session,
                            "messages": [{"role": "user", "content": text}],
                        })
                        self.assertEqual(reply["status"], 200, reply)
                        session = reply["body"]["moirai_session_id"]
                    stream = Stream(fixture, session)
                    self.assertTrue(stream.subscribed, implementation)
                    result = []
                    request = threading.Thread(
                        target=lambda: result.append(
                            fixture.native("conversation.compact", id=session)),
                        daemon=True)
                    request.start()
                    deadline = time.monotonic() + 10
                    waiting = []
                    while not waiting and time.monotonic() < deadline:
                        waiting = list((fixture.root / "sessions").glob(
                            "*/summary_reasoning_waiting"))
                        if not waiting:
                            time.sleep(0.02)
                    self.assertTrue(waiting, implementation)
                    events = stream.wait_for_type("reasoning", seconds=2)
                    self.assertTrue(events, (implementation, stream.events))
                    self.assertTrue(request.is_alive(), implementation)
                    self.assertEqual("".join(event["text"] for _, event in events), reasoning)
                    self.assertEqual({event["purpose"] for _, event in events}, {"compaction"})
                    final = stream.wait_for_type("text", seconds=2)
                    self.assertFalse(final, "the held model has not produced the summary yet")
                    waiting[0].with_name("summary_reasoning_release").touch()
                    request.join(timeout=20)
                    self.assertFalse(request.is_alive(), implementation)
                    self.assertEqual(result[0]["status"], "compacted")
                    final = stream.wait_for_type("text", seconds=2)
                    self.assertEqual("".join(event["text"] for _, event in final).strip(), SUMMARY.strip())
                    self.assertTrue(all(event["purpose"] == "compaction"
                                        for _, event in final))
                    prompts = trail.read_text().split("\n--\n")[:-1]
                    request_prompt = next(
                        prompt for prompt in prompts
                        if "Summarize this whole conversation so far" in prompt)
                    self.assertIn("<think>\n", request_prompt)
                    self.assertNotIn("<think>\n\n</think>", request_prompt)
                finally:
                    for waiting in (fixture.root / "sessions").glob(
                            "*/summary_reasoning_waiting"):
                        waiting.with_name("summary_reasoning_release").touch()
                    if "stream" in locals():
                        stream.close()
                        del stream
                    fixture.close()

    def test_a_summary_cut_off_by_the_generation_cap_is_kept_to_its_last_sentence_in_both(self):
        turns = [self.message("alpha"), self.message("beta")]
        cut = "Kept sentence one. Kept sentence two.\n- a list item cut of"
        results = [self.conversation(implementation, turns, summary=cut, FAKE_MOIRAE_SUMMARY_CUT="1")
                   for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        replies, prompts, _ = results[1]
        self.assertEqual([r["status"] for r in replies], [200, 200])
        self.assertIn(WARNING, replies[1]["body"]["choices"][0]["message"]["content"])
        seeded = prompts[-1]
        self.assertIn("Kept sentence two.", seeded)
        self.assertNotIn("cut of", seeded)

    def test_a_cut_off_summary_without_a_whole_sentence_is_an_error_in_both(self):
        turns = [self.message("alpha"), self.message("beta")]
        results = [self.conversation(implementation, turns, summary="no end in sight", FAKE_MOIRAE_SUMMARY_CUT="1")
                   for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        self.assertEqual([r["status"] for r in results[1][0]], [200, 502])
        self.assertIn("compaction summary is empty", json.dumps(results[1][0][1]["body"]))

    def test_older_messages_too_large_to_summarize_are_a_conflict_in_both(self):
        turns = [self.message("alpha"), self.message("beta")]
        results = [self.conversation(implementation, turns, compaction={"summary_max_chars": 512})
                   for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        replies = results[1][0]
        self.assertEqual([r["status"] for r in replies], [200, 409])
        self.assertIn("too large to summarize safely", json.dumps(replies[1]["body"]))

    def test_c_continues_after_a_summary_that_failed(self):
        """The turn that hit the failure is an error; the conversation, and the next turn, are intact."""
        turns = [self.message("alpha"), self.message("beta"), self.message("beta")]
        replies, prompts, canonical = self.conversation("c", turns, FAKE_MOIRAE_SUMMARY_FAIL="once")
        self.assertEqual([r["status"] for r in replies], [200, 502, 200])
        self.assertIn("compaction summary did not complete normally", json.dumps(replies[1]["body"]))
        self.assertIn(WARNING, replies[2]["body"]["choices"][0]["message"]["content"])
        # Failed turn: no change. Third turn: compacted from the conversation as the first turn left it.
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 2)
        self.assertEqual(sum("Earlier conversation summary" in prompt for prompt in prompts), 1)

    def test_c_restores_the_original_session_when_the_replacement_cannot_start(self):
        """The summary worked, then the replacement session failed to start. The turn is an error, but the
        original session is running again and the conversation goes on."""
        trail = Path(self.directory.name) / "trail-restore"
        # Sessions are created in order: the conversation's own, the summary's, then the replacement (3rd).
        fixture = self.fixture("c", trail, FAKE_MOIRAE_CREATE_FAIL_AT="3")
        try:
            def ask(text, session):
                return native_run(fixture, {"model": "granite", "moirai_session_id": session,
                                            "messages": [{"role": "user", "content": text}]})

            first = ask(self.message("alpha"), "new")
            session = first["body"]["moirai_session_id"]
            failed = ask(self.message("beta"), session)
            self.assertEqual(first["status"], 200)
            self.assertEqual(failed["status"], 502)
            self.assertIn("simulated session_create failure", json.dumps(failed["body"]))
            self.assertEqual(len(fixture.state()), 1, "the original session was started again")
            retried = ask(self.message("beta"), session)
            self.assertEqual(retried["status"], 200, retried)
            self.assertIn(WARNING, retried["body"]["choices"][0]["message"]["content"])
            canonical = json.loads((fixture.root / "ownership" / session / "conversation.json").read_text())
            self.assertEqual([m["role"] for m in canonical["messages"]], ["user", "assistant"] * 2)
        finally:
            fixture.close()

    def test_compaction_removes_the_sessions_it_replaced_and_its_summary_sessions(self):
        """Every compaction used to leave the session it replaced, and its summary session, on disk."""
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = self.fixture(implementation, Path(self.directory.name) / ("cleanup-" + implementation))
                try:
                    session = "new"
                    for topic in ("alpha", "beta", "gamma"):
                        result = native_run(fixture, {
                            "model": "granite", "moirai_session_id": session,
                            "messages": [{"role": "user", "content": self.message(topic)}]})
                        self.assertEqual(result["status"], 200, result)
                        session = result["body"]["moirai_session_id"]
                    engines = [path for path in (fixture.root / "sessions").iterdir() if path.is_dir()]
                    self.assertEqual(len(engines), 1, "only the engine session the conversation is using remains")
                    links = json.loads((fixture.root / "ownership" / session / "conversation.json")
                                       .read_text())["links"]
                    self.assertEqual([link["id"] for link in links], [engines[0].name])
                finally:
                    fixture.close()

    def test_summaries_roll_forward_and_a_long_chat_never_hits_the_summary_limit(self):
        """Compaction summarizes only what the last summary does not cover (after that summary, in runs
        that each fit the limit) and runs only when the compacted prompt outgrows the budget, so a chat
        far longer than summary_max_chars goes on, and most turns send just their new message."""
        turns = ["note %d: " % number + "lorem ipsum dolor " * 6 for number in range(12)]
        results = [self.conversation(implementation, turns, compaction={"summary_max_chars": 512})
                   for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        replies, prompts, canonical = results[1]
        self.assertEqual([r["status"] for r in replies], [200] * 12)
        self.assertEqual(len(canonical), 24)
        requests = [prompt for prompt in prompts if "<earlier_conversation>" in prompt]
        seeded = [prompt for prompt in prompts if prompt.startswith(
            "<|start_of_role|>system<|end_of_role|>Earlier conversation summary")]
        warned = [WARNING in r["body"]["choices"][0]["message"]["content"] for r in replies]
        self.assertGreaterEqual(len(requests), 2)
        self.assertLess(sum(warned), len(turns) - 3, "most turns must not compact")
        self.assertEqual(len(seeded), sum(warned), "each compaction seeds one new session")
        self.assertTrue(any("[earlier summary]\n" + SUMMARY in prompt for prompt in requests),
                        "a later summary starts from the one before it")
        # The first compaction already had more than summary_max_chars to summarize, in more than one run.
        self.assertGreater(len(requests), sum(warned))
        self.assertTrue(all(len(prompt) < 2 * 512 + 800 for prompt in requests))
        # A turn after a compaction goes to the same session, so its prompt is only the new message.
        self.assertGreaterEqual(len([prompt for prompt in prompts if prompt.startswith("note ")]), 4)

    def chat(self, implementation, turns, restarts, **kwargs):
        """Prompts of a managed chat whose gateway is restarted (as `restarts` names) before some turns."""
        trail = Path(self.directory.name) / ("chat-%s-%d" % (implementation, len(list(Path(self.directory.name).iterdir()))))
        fixture = self.fixture(implementation, trail, {"summary_max_chars": 2000}, **kwargs)
        session, mark = "new", {}
        try:
            for number, text in enumerate(turns):
                if number in restarts:
                    mark[number] = len(trail.read_text().split("\n--\n")) - 1
                    self.assertTrue((fixture.root / "ownership" / session / "compaction.json").exists())
                    if restarts[number] != implementation:
                        fixture.release(session)    # a handoff to the other gateway starts with the session released
                    fixture.restart(restarts[number])
                result = native_run(fixture, {"model": "granite", "moirai_session_id": session,
                                              "messages": [{"role": "user", "content": text}]})
                self.assertEqual(result["status"], 200, (number, result))
                session = result["body"]["moirai_session_id"]
            return trail.read_text().split("\n--\n")[:-1], mark
        finally:
            fixture.close()

    def test_a_restarted_gateway_goes_on_from_the_summary_it_saved(self):
        """The summary is kept with the conversation, so after a restart the next compaction summarizes
        only what the summary does not cover, after that summary, instead of the whole chat again. The
        The C gateway may go on from the Python one's file: both write and read the same one. (The
        other way round Python cannot take over a C conversation on this template, saved summary or not.)"""
        turns = ["note %d: " % number + "lorem ipsum dolor " * 6 for number in range(16)]
        for first, second in (("python", "python"), ("c", "c"), ("python", "c")):
            with self.subTest(first=first, then=second):
                prompts, mark = self.chat(first, turns, {7: second})
                after = [prompt for prompt in prompts[mark[7]:] if "<earlier_conversation>" in prompt]
                self.assertTrue(after, "the chat compacts again after the restart")
                self.assertTrue(all("[earlier summary]\n" + SUMMARY in prompt for prompt in after), after)
                self.assertFalse(any("note 0:" in prompt for prompt in after),
                                 "the earliest messages are not summarized a second time")

    def test_a_saved_summary_of_another_history_is_not_used(self):
        turns = ["note %d: " % number + "lorem ipsum dolor " * 6 for number in range(16)]
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                trail = Path(self.directory.name) / ("stale-%s" % implementation)
                fixture = self.fixture(implementation, trail, {"summary_max_chars": 2000})
                try:
                    session = "new"
                    for number, text in enumerate(turns):
                        if number == 7:
                            record = fixture.root / "ownership" / session / "compaction.json"
                            data = json.loads(record.read_text())
                            data["digest"] = "0" * 64
                            record.write_text(json.dumps(data))
                            record.chmod(0o600)
                            fixture.restart()
                        result = native_run(fixture, {"model": "granite", "moirai_session_id": session,
                                                      "messages": [{"role": "user", "content": text}]})
                        self.assertEqual(result["status"], 200, (number, result))
                        session = result["body"]["moirai_session_id"]
                    prompts = trail.read_text().split("\n--\n")[:-1]
                finally:
                    fixture.close()
                # The first compaction after the restart starts from the beginning, not from the stale summary.
                after = [prompt for prompt in prompts if "<earlier_conversation>" in prompt]
                self.assertIn("note 0:", after[-1] if len(after) == 1 else " ".join(after[1:]))

    def test_a_saved_summary_that_is_not_private_or_valid_is_not_used(self):
        turns = ["note %d: " % number + "lorem ipsum dolor " * 6 for number in range(16)]
        damage = {
            "world-readable": lambda path, data: path.chmod(0o644),
            "not json": lambda path, data: path.write_text("{"),
            "extra key": lambda path, data: path.write_text(json.dumps(dict(data, extra=1))),
            "empty summary": lambda path, data: path.write_text(json.dumps(dict(data, summary="  "))),
            "covers zero": lambda path, data: path.write_text(json.dumps(dict(data, covers=0))),
        }
        for implementation in ("python", "c"):
            for name, harm in damage.items():
                with self.subTest(implementation=implementation, damage=name):
                    trail = Path(self.directory.name) / ("damaged-%s-%s" % (implementation, name.replace(" ", "-")))
                    fixture = self.fixture(implementation, trail, {"summary_max_chars": 2000})
                    try:
                        session = "new"
                        for number, text in enumerate(turns):
                            if number == 7:
                                record = fixture.root / "ownership" / session / "compaction.json"
                                data = json.loads(record.read_text())
                                harm(record, data)
                                fixture.restart()
                            result = native_run(fixture, {
                                "model": "granite", "moirai_session_id": session,
                                "messages": [{"role": "user", "content": text}]})
                            self.assertEqual(result["status"], 200, (number, result))
                            session = result["body"]["moirai_session_id"]
                        prompts = trail.read_text().split("\n--\n")[:-1]
                    finally:
                        fixture.close()
                    after = [prompt for prompt in prompts if "<earlier_conversation>" in prompt]
                    self.assertIn("note 0:", " ".join(after[1:]))

    def test_c_history_search_survives_compaction_and_the_summary_says_how_far_to_trust_it(self):
        """A compacted session still offers the history tool, and the summary is part of its tool prompt."""
        turns = [self.message("alpha"), self.message("beta"), self.message("gamma")]
        replies, prompts, canonical = self.conversation(
            "c", turns, FAKE_MOIRAE_HISTORY_TOOL="1", MOIRAI_LIFECYCLE_FAKE_HISTORY="1")
        self.assertEqual([r["status"] for r in replies], [200, 200, 200])
        seeded = [prompt for prompt in prompts
                  if prompt.startswith("<|start_of_role|>system<|end_of_role|>You may call only the listed tools")]
        self.assertEqual(len(seeded), 3, "the first turn and each compaction start a session with the tool")
        for prompt in seeded:
            self.assertIn("history_semantic_search", prompt)
        for prompt in seeded[1:]:
            system = prompt.split("<|end_of_text|>", 1)[0]
            self.assertIn("\nEarlier canonical conversation summary:\n" + SUMMARY, system)
            self.assertIn("Verify uncertain facts through history search.", system)
            self.assertEqual(prompt.count("Earlier conversation summary"), 0, "the summary is not repeated as a turn")
        self.assertNotIn("Earlier canonical conversation summary", seeded[0])
        self.assertEqual([role for role, _ in canonical], ["user", "assistant"] * 3)

    def test_compaction_needs_a_managed_conversation(self):
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = self.fixture(implementation, Path(self.directory.name) / "unmanaged")
                try:
                    result = native_run(fixture, {
                        "model": "granite", "messages": [{"role": "user", "content": "hello"}]})
                    self.assertEqual(result["status"], 502)
                    self.assertIn("compaction requires a managed conversation", json.dumps(result["body"]))
                finally:
                    fixture.close()

    def check_config(self, implementation, model):
        """Runs --check-config on a configuration holding one model; returns (exit status, stderr)."""
        path = Path(self.directory.name) / ("config-%s.json" % implementation)
        command = lambda role: [sys.executable, str(FAKE), role]  # noqa: E731
        spec = {role: command(role) for role in ("session_create", "backend", "shutdown")}
        spec.update(input_frontend=command("input"), output_frontend=command("output"))
        spec.update(model)
        path.write_text(json.dumps({"models": {"granite": spec}}))
        launch = [sys.executable, "-m", "moirai"] if implementation == "python" else [str(C_GATEWAY)]
        run = subprocess.run(launch + ["--check-config", "--config", str(path)], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
        return run.returncode, run.stderr

    def test_configuration_is_checked_the_same_way(self):
        valid = dict(self.compaction)
        cases = [
            (dict(valid, surprise=1), "compaction must be an object with supported fields"),
            (dict(valid, context_tokens=100), "compaction context_tokens must be at least 512"),
            (dict(valid, reserve_tokens=1024), "compaction reserve_tokens must be between 128 and context_tokens"),
            (dict(valid, recent_messages=1), "compaction recent_messages must be between 2 and 50"),
            (dict(valid, summary_max_chars=100), "compaction summary_max_chars must be between 512 and 400000"),
            (dict(valid, summary_max_chars=400001),
             "compaction summary_max_chars must be between 512 and 400000"),
            (dict(valid, summary_chunk_chars=100), "compaction summary_chunk_chars must be between 512 and 400000"),
            (dict(valid, managed_only="yes"), "compaction managed_only must be true or false"),
            (dict(valid, summary_in_session=1), "compaction summary_in_session must be true or false"),
            (dict(valid, post_turn_fraction=0), "compaction post_turn_fraction must be greater than 0 and at most 1"),
            (dict(valid, post_turn_fraction=1.1),
             "compaction post_turn_fraction must be greater than 0 and at most 1"),
        ]
        for implementation in ("python", "c"):
            self.assertEqual(self.check_config(implementation, {"chat_template": "granite-4.0-h-small",
                                                                "compaction": valid})[0], 0, implementation)
            self.assertEqual(self.check_config(
                implementation, {"chat_template": "granite-4.2-30b-512k",
                                 "compaction": valid})[0], 0, implementation)
            without_context = {key: value for key, value in valid.items() if key != "context_tokens"}
            self.assertEqual(self.check_config(implementation, {"chat_template": "granite-4.0-h-small",
                                                                "compaction": dict(without_context, managed_only=True,
                                                                                   summary_chunk_chars=40000)})[0],
                             0, implementation)
            for compaction, message in cases:
                with self.subTest(implementation=implementation, expected=message):
                    status, stderr = self.check_config(implementation, {"chat_template": "granite-4.0-h-small",
                                                                         "compaction": compaction})
                    self.assertNotEqual(status, 0)
                    self.assertIn(message, stderr)
            # RWKV-7 and Mamba-Codestral start a full history over themselves, so they never compact.
            for template in ("bitnet-b1.58-2b-4t", "rwkv7-1.5b-20260805", "mamba-codestral-7b"):
                with self.subTest(implementation=implementation, template=template):
                    status, stderr = self.check_config(implementation, {"chat_template": template,
                                                                         "compaction": valid})
                    self.assertNotEqual(status, 0)
                    self.assertIn(
                        "compaction requires a replayable ChatML-style, granite_h, devstral, qwen3_5 or muse template",
                        stderr)

    def test_retrieval_configuration_is_checked_the_same_way(self):
        lexical = {"mode": "lexical"}
        cases = [
            ([], "compaction retrieval must be an object with supported fields"),
            ({"surprise": 1}, "compaction retrieval must be an object with supported fields"),
            ({"mode": "fuzzy"}, "compaction retrieval mode must be lexical, semantic or hybrid"),
            (dict(lexical, provider="gpu"), "compaction retrieval provider must be native or python"),
            ({}, "compaction retrieval requires a local MiniLM model_dir"),
            ({"model_dir": "/models/minilm"}, "native compaction retrieval requires native_bin and native_weights"),
            (dict(lexical, per_turn="yes"), "compaction retrieval per_turn must be true or false"),
            (dict(lexical, limit=9), "compaction retrieval limit must be between 1 and 8"),
            (dict(lexical, min_score=2), "compaction retrieval min_score must be between 0 and 1"),
        ]
        model = {"chat_template": "granite-4.0-h-small"}
        for implementation in ("python", "c"):
            valid = dict(lexical, limit=3, min_score=0.5, per_turn=True)
            self.assertEqual(self.check_config(implementation, dict(
                model, compaction=dict(self.compaction, retrieval=valid)))[0], 0, implementation)
            for retrieval, message in cases:
                with self.subTest(implementation=implementation, expected=message):
                    status, stderr = self.check_config(implementation, dict(
                        model, compaction=dict(self.compaction, retrieval=retrieval)))
                    self.assertNotEqual(status, 0)
                    self.assertIn(message, stderr)
        # The embedder only exists natively in the C gateway.
        python_embedder = {"mode": "semantic", "provider": "python", "model_dir": "/models/minilm"}
        status, stderr = self.check_config("c", dict(
            model, compaction=dict(self.compaction, retrieval=python_embedder)))
        self.assertNotEqual(status, 0)
        self.assertIn("provider python is not available in the C gateway", stderr)
        self.assertEqual(self.check_config("python", dict(
            model, compaction=dict(self.compaction, retrieval=python_embedder)))[0], 0)

    def test_a_session_seeded_from_a_summary_gets_the_messages_that_match_the_question_in_both(self):
        turns = ["remember that the zebra password is marmalade. " + self.message("alpha"),
                 self.message("beta"), self.message("gamma"),
                 "what is the zebra password? " + self.message("delta")]
        retrieval = {"mode": "lexical", "limit": 1}
        results = [self.conversation(implementation, turns, compaction={"retrieval": retrieval})
                   for implementation in ("python", "c")]
        self.assertEqual(results[1], results[0])
        replies, prompts, canonical = results[1]
        self.assertEqual([r["status"] for r in replies], [200] * 4)
        seeded = [prompt for prompt in prompts if prompt.startswith(
            "<|start_of_role|>system<|end_of_role|>Earlier conversation summary")]
        self.assertEqual(len(seeded), 3)
        self.assertNotIn("zebra", seeded[1], "the second seeding is for a question that has nothing to do with it")
        self.assertIn("Earlier messages that may be relevant to the latest question (as they were said; "
                      "they may not bear on it):\n[user]\nremember that the zebra password is marmalade.",
                      seeded[2])
        self.assertTrue(all("Earlier messages that may be relevant" not in content
                            for role, content in canonical if role == "user"))

    def test_each_question_of_a_live_session_gets_its_matching_messages_in_both_when_asked_to(self):
        turns = ["note %d: " % number + "lorem ipsum dolor " * 6 + ("amber" if number == 2 else "")
                 for number in range(12)]
        turns[9] = "note 9: what was amber? " + "lorem ipsum dolor " * 6
        asked = {"mode": "lexical", "limit": 1, "per_turn": True}
        # A budget well away from the point where the gateways' token counts of an echoed prompt (which holds
        # template markers) could part, so that the two compact at the same turns.
        results = {per_turn: [self.conversation(implementation, turns, compaction={
            "summary_max_chars": 2000, "context_tokens": 1500, "retrieval": dict(asked, per_turn=per_turn)})
            for implementation in ("python", "c")] for per_turn in (True, False)}
        for per_turn, (python, c) in results.items():
            self.assertEqual(c, python, per_turn)
        prompts = results[True][1][1]
        marked = [prompt for prompt in prompts if prompt.startswith("Earlier messages that may be relevant to the "
                                                                     "question below")]
        self.assertTrue(marked, "a live turn is given the earlier messages")
        self.assertTrue(all("\n\nThe question:\nnote " in prompt for prompt in marked))
        self.assertTrue(any("[user]\nnote 2: " in prompt and "\n\nThe question:\nnote 9: what was amber?" in prompt
                            for prompt in marked), "the question about amber is given the message that has it")
        self.assertFalse([prompt for prompt in results[False][1][1]
                          if prompt.startswith("Earlier messages that may be relevant to the question below")])
        self.assertTrue(all("The question:" not in content for role, content in results[True][1][2]
                            if role == "user"))

    def test_each_gateway_needs_its_own_tokenizer(self):
        without_vocabulary = {key: value for key, value in self.compaction.items() if key != "aot_vocabulary"}
        without_tokenizer = {key: value for key, value in self.compaction.items() if key != "tokenizer"}
        status, stderr = self.check_config("c", {"chat_template": "granite-4.0-h-small",
                                                  "compaction": without_vocabulary})
        self.assertNotEqual(status, 0)
        self.assertIn("compaction requires aot_vocabulary", stderr)
        status, stderr = self.check_config("python", {"chat_template": "granite-4.0-h-small",
                                                       "compaction": without_tokenizer})
        self.assertNotEqual(status, 0)
        self.assertIn("compaction requires a local tokenizer JSON path", stderr)
        # The C gateway does not read the Hugging Face tokenizer, so it may be left out.
        self.assertEqual(self.check_config("c", {"chat_template": "granite-4.0-h-small",
                                                  "compaction": without_tokenizer})[0], 0)
        missing = dict(self.compaction, aot_vocabulary=str(Path(self.directory.name) / "missing.bin"))
        status, stderr = self.check_config("c", {"chat_template": "granite-4.0-h-small", "compaction": missing})
        self.assertNotEqual(status, 0)
        self.assertIn("compaction aot_vocabulary must be an existing file", stderr)


if __name__ == "__main__":
    unittest.main()
