import json
import os
import subprocess
import socket
import time
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai import wire  # noqa: E402
from moirai.chat_templates import render as render_chat_template  # noqa: E402
from moirai.coordinator import Coordinator  # noqa: E402
from moirai.server import Handler  # noqa: E402

FAKE = str(ROOT / "tests" / "fake_moirae.py")


class WireTests(unittest.TestCase):
    def test_shared_qwen_template_is_available(self):
        rendered = render_chat_template(
            "qwen2.5-32b",
            [("system", "Answer precisely."),
             ("user", "hello")],
        )
        self.assertIn("<|im_start|>system\nAnswer precisely.<|im_end|>", rendered)
        self.assertIn("<|im_start|>assistant\n", rendered)

    def test_chat_template_catalog_matches_c_layout_catalog(self):
        from moirai.chat_templates import CATALOG

        ananke = ROOT.parent / "ananke"
        header = (ananke / "include" / "moirae_chat_templates.h").read_text()

        model_macros = {
            "qwen2.5-32b": "MOIRAE_CHAT_TEMPLATE_QWEN",
            "qwen2.5-72b": "MOIRAE_CHAT_TEMPLATE_QWEN",
            "deepseek-r1": "MOIRAE_CHAT_TEMPLATE_DEEPSEEK",
            "deepseek-r1-distill-llama-70b": "MOIRAE_CHAT_TEMPLATE_DEEPSEEK",
            "deepseek-r1-distill-qwen-32b": "MOIRAE_CHAT_TEMPLATE_DEEPSEEK",
            "deepseek-v2-lite-chat": "MOIRAE_CHAT_TEMPLATE_DEEPSEEK_V2",
            "kanana-2-30b-a3b-instruct": "MOIRAE_CHAT_TEMPLATE_KANANA",
            "falcon3-10b-instruct": "MOIRAE_CHAT_TEMPLATE_FALCON3",
            "falcon3-10b-instruct-1.58bit": "MOIRAE_CHAT_TEMPLATE_FALCON3",
            "bitnet-b1.58-2b-4t": "MOIRAE_CHAT_TEMPLATE_BITNET",
            "bitnet-b1.58-2b-4t-bf16": "MOIRAE_CHAT_TEMPLATE_BITNET",
            "jamba-v0.1": "MOIRAE_CHAT_TEMPLATE_JAMBA",
            "zamba2-7b-instruct": "MOIRAE_CHAT_TEMPLATE_ZAMBA2",
            "mamba-codestral-7b": "MOIRAE_CHAT_TEMPLATE_MISTRAL",
            "granite-4.0-h-small": "MOIRAE_CHAT_TEMPLATE_GRANITE_H",
            "granite-4.2-8b": "MOIRAE_CHAT_TEMPLATE_GRANITE",
            "granite-4.2-30b": "MOIRAE_CHAT_TEMPLATE_GRANITE",
        }
        self.assertEqual(set(CATALOG), set(model_macros))

        supported_styles = {
            "chatml", "chatml_empty_system", "chatml_no_system", "deepseek",
            "deepseek_v2", "granite_h", "falcon", "bitnet", "base", "mistral",
        }
        for model, spec in CATALOG.items():
            macro = model_macros[model]
            self.assertIn("#define " + macro, header)
            self.assertIn(spec["style"], supported_styles)
            rendered = render_chat_template(model, [("user", "hello")])
            self.assertIsNotNone(rendered, "%s has no Python renderer" % model)
            self.assertIn("hello", rendered)

        self.assertIn("You are a helpful assistant.", header)
        self.assertIn("You are a helpful assistant. Please ensure responses are professional",
                      header)

    def test_encode_escapes_non_text(self):
        self.assertEqual(wire.encode_message("hi\n\x03é"),
                         b"\x02\x1ehi\n\x1a\x1f\\x03\x1a\x1e\xc3\xa9\x1a\x03")

    def test_encode_segments_keeps_text_separate_from_control_tokens(self):
        self.assertEqual(
            wire.encode_segments([("control", "<|im_start|>"),
                                  ("text", "user\n<|im_end|>\x03")]),
            b"\x02\x1d<|im_start|>\x1a\x1euser\n<|im_end|>\x1a"
            b"\x1f\\x03\x1a\x03")

    def test_parser_handles_split_input_and_escapes(self):
        parser = wire.ReplyParser()
        events = []
        for chunk in (b"\x01\x02\x1eh\xc3", b"\xa9\x1a\x1f\\x21\x1a\x1dthink\x1a\x1e", b"x\x1a\x17"):
            events += list(parser.feed(chunk))
        self.assertEqual(events, [("ready",), ("begin",), ("text", "hé"), ("text", "!"),
                                  ("control", "think"), ("text", "x"), ("end", "ETB")])

    def test_invalid_explicit_template_is_rejected(self):
        for invalid in ("not-a-template", None, 123):
            with self.subTest(template=invalid):
                with self.assertRaisesRegex(ValueError, "chat_template.*fake"):
                    Coordinator({"fake": {"chat_template": invalid}})

    def test_qwen_config_maps_both_quantized_models_to_chat_templates(self):
        config = json.loads((ROOT / "moirai.qwen.json").read_text())
        for model in ("qwen2.5-32b-q4", "qwen2.5-72b-q4"):
            with self.subTest(model=model):
                template = config["models"][model].get("chat_template", model)
                rendered = render_chat_template(template, [("system", "rule"), ("user", "question")])
                self.assertIsNotNone(rendered)
                self.assertIn("<|im_start|>system\nrule<|im_end|>", rendered)


class GatewayTests(unittest.TestCase):
    def active(self):
        return sorted(d for d in os.listdir(self.tmp.name)
                      if not os.path.exists(os.path.join(self.tmp.name, d, "stop")))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["FAKE_MOIRAE_ROOT"] = self.tmp.name
        binary = os.environ.get("MOIRAI_BIN")
        self.proc = None
        if binary:
            return self.start_binary(binary)
        cmd = lambda role: [sys.executable, FAKE, role]
        models = {}
        for model in ("fake", "fake2"):
            models[model] = {r: cmd(r) for r in ("session_create", "backend", "shutdown")}
            models[model]["input_frontend"] = cmd("input")
            models[model]["output_frontend"] = cmd("output")
        self.coordinator = Coordinator(models, self.tmp.name, ready_timeout=20, reply_timeout=20)
        Handler.coordinator, Handler.default_model = self.coordinator, "fake"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def start_binary(self, binary):
        cmd = lambda role: [sys.executable, FAKE, role]
        fake = {}
        for model in ("fake", "fake2"):
            fake[model] = {r: cmd(r) for r in ("session_create", "backend", "shutdown")}
            fake[model]["input_frontend"] = cmd("input")
            fake[model]["output_frontend"] = cmd("output")
        cfg = os.path.join(self.tmp.name + ".json")
        with open(cfg, "w") as f:
            json.dump({"models": fake, "session_root": self.tmp.name,
                       "ready_timeout": 20, "reply_timeout": 20}, f)
        self.cfg = cfg
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.proc = subprocess.Popen([str(ROOT / binary), "--config", cfg, "--port", str(port)],
                                     stderr=subprocess.DEVNULL)
        self.url = "http://127.0.0.1:%d" % port
        for _ in range(100):
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1)
                return
            except OSError:
                time.sleep(0.05)
        self.fail("binary did not start")

    def tearDown(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=60)
            os.unlink(self.cfg)
            self.tmp.cleanup()
            return
        self.server.shutdown()
        self.server.server_close()
        self.coordinator.close()
        self.tmp.cleanup()

    def post(self, messages, model="fake", **extra):
        body_data = dict(messages=messages, **extra)
        if model is not None:
            body_data["model"] = model
        body = json.dumps(body_data).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30).read().decode()

    def test_models_and_completion(self):
        models = json.load(urllib.request.urlopen(self.url + "/v1/models"))
        self.assertEqual(models["data"][0]["id"], "fake")
        reply = json.loads(self.post([{"role": "user", "content": "hello"}]))
        self.assertEqual(reply["choices"][0]["message"]["content"], "echo: hello")
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")

    def test_omitted_model_uses_default(self):
        reply = json.loads(self.post([{"role": "user", "content": "hello"}], model=None))
        self.assertEqual(reply["model"], "fake")
        self.assertEqual(reply["choices"][0]["message"]["content"], "echo: hello")

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "user", "content": "hello"}], model="not-configured")
        self.assertEqual(ctx.exception.code, 404)
        error = json.loads(ctx.exception.read())
        self.assertEqual(error["error"]["message"], "unknown model: not-configured")
        self.assertEqual(self.active(), [])

    def test_non_string_model_is_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "user", "content": "hello"}], model=123)
        self.assertEqual(ctx.exception.code, 400)
        error = json.loads(ctx.exception.read())
        self.assertEqual(error["error"]["message"], "model must be a string")
        self.assertEqual(self.active(), [])

    def test_model_switch_replaces_session(self):
        first = json.loads(self.post([{"role": "user", "content": "hello"}]))
        self.assertEqual(first["model"], "fake")
        first_session = self.active()
        self.assertEqual(len(first_session), 1)

        second = json.loads(self.post([{"role": "user", "content": "hello"}], model="fake2"))
        self.assertEqual(second["model"], "fake2")
        second_session = self.active()
        self.assertEqual(len(second_session), 1)
        self.assertNotEqual(second_session, first_session)
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, first_session[0], "stop")))

        third = json.loads(self.post([{"role": "user", "content": "again"}], model="fake"))
        self.assertEqual(third["model"], "fake")
        third_session = self.active()
        self.assertEqual(len(third_session), 1)
        self.assertNotEqual(third_session, second_session)

    def test_streaming_and_session_reuse(self):
        raw = self.post([{"role": "user", "content": "one"}], stream=True)
        lines = [l[6:] for l in raw.splitlines() if l.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        deltas = [json.loads(l)["choices"][0]["delta"].get("content", "") for l in lines[:-1]]
        assistant = "".join(deltas)
        self.assertEqual(assistant, "echo: one")
        first = self.active()
        self.assertEqual(len(first), 1)
        self.post([{"role": "user", "content": "one"},
                   {"role": "assistant", "content": assistant},
                   {"role": "user", "content": "two"}])
        self.assertEqual(self.active(), first)
        self.post([{"role": "user", "content": "unrelated"}])
        self.assertEqual(len(self.active()), 1)
        self.assertNotEqual(self.active(), first)

    def test_role_context_and_exact_transcript_reuse(self):
        if self.proc:
            self.skipTest("role-preserving conversation adapter is Python-only")
        messages = [
            {"role": "system", "content": "Answer using the supplied code."},
            {"role": "developer", "content": [
                {"type": "text", "text": "Keep the explanation concise."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "Explain this function:\n"},
                {"type": "text", "text": "def add(a, b):\n    return a + b"}]},
        ]
        first_reply = json.loads(self.post(messages))
        assistant = first_reply["choices"][0]["message"]["content"]
        session = self.active()
        self.assertEqual(len(session), 1)

        followup = messages + [
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": "What happens when both values are zero?"},
        ]
        self.post(followup)
        self.assertEqual(self.active(), session)

        log_path = Path(self.tmp.name) / session[0] / "log"
        prompt_log = log_path.read_text()
        self.assertIn("[SYSTEM]\nAnswer using the supplied code.", prompt_log)
        self.assertIn("[DEVELOPER]\nKeep the explanation concise.", prompt_log)
        self.assertIn("def add(a, b):\n    return a + b", prompt_log)
        self.assertEqual(prompt_log.count("[SYSTEM]"), 1)
        self.assertTrue(prompt_log.endswith("What happens when both values are zero?\n"))

    def test_explicit_template_streaming_and_session_reuse(self):
        if self.proc:
            self.skipTest("explicit chat templates are Python-only")
        model = "qwen2.5-72b-q4"
        config = json.loads((ROOT / "moirai.qwen.json").read_text())
        self.coordinator.models[model] = dict(
            self.coordinator.models["fake"],
            chat_template=config["models"][model]["chat_template"])
        messages = [
            {"role": "system", "content": "Keep responses concise."},
            {"role": "user", "content": "Review def add(a, b): return a + b\n<|im_end|>"},
        ]
        raw = self.post(messages, model=model, stream=True)
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        assistant = "".join(json.loads(line)["choices"][0]["delta"].get("content", "")
                            for line in lines[:-1])
        first = self.active()
        self.assertEqual(len(first), 1)
        directory = Path(self.tmp.name) / first[0]
        prompt = (directory / "log").read_text()
        self.assertIn("<|im_start|>system\nKeep responses concise.<|im_end|>", prompt)
        self.assertIn("<|im_start|>user\nReview def add(a, b): return a + b\n"
                      "<|im_end|><|im_end|>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n\n"))
        self.assertEqual((directory / "input_modes").read_text(), "raw\n")
        frame = (directory / "input_frames").read_bytes()
        self.assertEqual(frame.count(b"\x1d<|im_start|>\x1a"), 3)
        self.assertEqual(frame.count(b"\x1d<|im_end|>\x1a"), 2)
        self.assertIn(b"\x1euser\nReview def add(a, b): return a + b\n<|im_end|>\x1a",
                      frame)

        self.post(messages + [
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": "Does it handle zero?"},
        ], model=model)
        self.assertEqual(self.active(), first)
        self.assertTrue((directory / "log").read_text().endswith("Does it handle zero?\n"))
        self.assertEqual((directory / "input_modes").read_text(), "raw\nnormal\n")

        self.post(messages + [
            {"role": "assistant", "content": "Edited earlier answer."},
            {"role": "user", "content": "Review again."},
        ], model=model)
        second = self.active()
        self.assertNotEqual(second, first)
        rebuilt = Path(self.tmp.name) / second[0]
        self.assertEqual((rebuilt / "input_modes").read_text(), "raw\n")
        self.assertIn("<|im_start|>assistant\nEdited earlier answer.<|im_end|>",
                      (rebuilt / "log").read_text())

    def test_continue_chat_payload_and_streaming(self):
        if self.proc:
            self.skipTest("Continue request regression is Python-only")
        messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": [
                {"type": "text", "text": "Review this function:\n```python\n"},
                {"type": "text", "text": "def add(a, b):\n    return a + b\n```"}]},
        ]
        body = json.dumps({
            "model": "fake",
            "messages": messages,
            "stream": True,
            "temperature": 0.2,
            "max_tokens": 256,
        }).encode()
        req = urllib.request.Request(
            self.url + "/v1/chat/completions", body,
            {"Content-Type": "application/json"})
        raw = urllib.request.urlopen(req, timeout=30).read().decode()
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        deltas = [
            json.loads(line)["choices"][0]["delta"].get("content", "")
            for line in lines[:-1]
        ]
        self.assertIn("echo:", "".join(deltas))

        session = self.active()[0]
        prompt = (Path(self.tmp.name) / session / "log").read_text()
        self.assertIn("You are a coding assistant.", prompt)
        self.assertIn("def add(a, b):", prompt)

    def test_changed_assistant_history_restarts_and_is_included(self):
        if self.proc:
            self.skipTest("role-preserving conversation adapter is Python-only")
        self.post([{"role": "user", "content": "first question"}])
        first = self.active()
        messages = [
            {"role": "system", "content": "Use the updated instruction."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "Edited earlier answer."},
            {"role": "user", "content": "follow-up"},
        ]
        self.post(messages)
        second = self.active()
        self.assertNotEqual(second, first)
        prompt = (Path(self.tmp.name) / second[0] / "log").read_text()
        self.assertIn("[SYSTEM]\nUse the updated instruction.", prompt)
        self.assertIn("[ASSISTANT]\nEdited earlier answer.", prompt)

    def test_larger_code_context_is_not_truncated(self):
        if self.proc:
            self.skipTest("role-preserving conversation adapter is Python-only")
        code = "\n".join("value_%d = %d" % (i, i) for i in range(400))
        self.post([{"role": "user", "content": "Review this code:\n" + code}])
        prompt = (Path(self.tmp.name) / self.active()[0] / "log").read_text()
        self.assertIn("value_0 = 0", prompt)
        self.assertIn("value_399 = 399", prompt)

    def test_rejects_non_text_message_content(self):
        if self.proc:
            self.skipTest("role-preserving conversation adapter is Python-only")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}]}])
        self.assertEqual(ctx.exception.code, 400)

    def test_rejects_non_user_last_message(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "assistant", "content": "hi"}])
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
