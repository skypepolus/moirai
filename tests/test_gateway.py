import json
import os
import shutil
import signal
import contextlib
import io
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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai import wire  # noqa: E402
from moirai.chat_templates import render as render_chat_template  # noqa: E402
from moirai.coordinator import Coordinator, EngineError, Session  # noqa: E402
from moirai.config import validate as validate_config  # noqa: E402
from moirai.server import Handler  # noqa: E402

FAKE = str(ROOT / "tests" / "fake_moirae.py")


def _capture_engine_error(coordinator, cancelled=None):
    try:
        with coordinator.admission(cancelled):
            return None
    except EngineError as exc:
        return str(exc)


@unittest.skipIf(os.environ.get("MOIRAI_BIN"), "Python gateway lifecycle tests")
class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sessions = self.root / "sessions"
        self.sessions.mkdir()
        cmd = lambda role: [sys.executable, FAKE, role]
        model = {role: cmd(role) for role in ("session_create", "backend", "shutdown")}
        model["input_frontend"], model["output_frontend"] = cmd("input"), cmd("output")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"models": {"fake": model},
                                           "session_root": str(self.sessions),
                                           "ownership_root": str(self.root / "ownership"),
                                           "ready_timeout": 5, "reply_timeout": 5}))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = "http://127.0.0.1:%d" % self.port
        self.processes = []
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        for directory in self.sessions.iterdir():
            (directory / "stop").touch()
            (directory / "release").touch()
        for proc in self.processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    def start_gateway(self, hold_reply=False):
        # Reproduce a detached launcher that inherited an ignored SIGINT.
        launcher = ("import os, signal, sys; "
                    "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                    "os.execv(sys.executable, [sys.executable, '-m', 'moirai'] + sys.argv[1:])")
        env = dict(os.environ, FAKE_MOIRAE_ROOT=str(self.sessions))
        if hold_reply:
            env["FAKE_MOIRAE_HOLD_REPLY"] = "1"
        proc = subprocess.Popen([sys.executable, "-c", launcher, "--config",
                                 str(self.config), "--port", str(self.port)],
                                cwd=ROOT, env=env, start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes.append(proc)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self.fail("gateway exited during startup: %s" % proc.returncode)
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=1) as response:
                    self.assertEqual(json.load(response)["status"], "ok")
                return proc
            except OSError:
                time.sleep(0.05)
        self.fail("gateway did not start")

    def post(self, messages):
        body = json.dumps({"model": "fake", "messages": messages}).encode()
        request = urllib.request.Request(self.url + "/v1/chat/completions", body,
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    def check_shutdown_and_restart(self, sig):
        proc = self.start_gateway()
        first = [{"role": "user", "content": "remember cobalt"}]
        answer = self.post(first)
        active = [d for d in self.sessions.iterdir() if not (d / "stop").exists()]
        self.assertEqual(len(active), 1)
        old = active[0]
        pids = [int((old / (role + ".pid")).read_text())
                for role in ("backend", "output")]
        proc.send_signal(sig)
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertTrue((old / "stop").exists())
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

        restarted = self.start_gateway()
        followup = first + [{"role": "assistant", "content": answer},
                            {"role": "user", "content": "what did I say?"}]
        self.post(followup)
        active = [d for d in self.sessions.iterdir() if not (d / "stop").exists()]
        self.assertEqual(len(active), 1)
        self.assertNotEqual(active[0], old)
        prompt = (active[0] / "log").read_text()
        self.assertIn("remember cobalt", prompt)
        self.assertIn(answer, prompt)
        self.assertIn("what did I say?", prompt)
        restarted.send_signal(signal.SIGTERM)
        self.assertEqual(restarted.wait(timeout=10), 0)

    def test_detached_sigint_shutdown_and_restart(self):
        self.check_shutdown_and_restart(signal.SIGINT)

    def test_detached_sigterm_shutdown_and_restart(self):
        self.check_shutdown_and_restart(signal.SIGTERM)

    def test_shutdown_waits_for_active_generation(self):
        proc = self.start_gateway(hold_reply=True)
        result = []

        def request():
            try:
                result.append(self.post([{"role": "user", "content": "in flight"}]))
            except Exception as exc:
                result.append(exc)

        thread = threading.Thread(target=request, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            sessions = list(self.sessions.iterdir())
            if sessions and (sessions[0] / "waiting").exists():
                break
            time.sleep(0.05)
        else:
            self.fail("generation did not start")
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        self.assertIsNone(proc.poll())
        proc.send_signal(signal.SIGINT)
        (sessions[0] / "release").touch()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, ["echo: in flight"])
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertTrue((sessions[0] / "stop").exists())

    def test_busy_generation_is_not_queued_during_closing(self):
        coordinator = Coordinator({"fake": {}}, queue_limit=0)
        coordinator._lock.acquire()
        started = threading.Event()
        errors = []

        def generate():
            started.set()
            try:
                list(coordinator.generate("fake", [("user", "hello")]))
            except EngineError as exc:
                errors.append(str(exc))

        request = threading.Thread(target=generate)
        request.start()
        self.assertTrue(started.wait(timeout=2))
        thread = threading.Thread(target=coordinator.close)
        thread.start()
        try:
            self.assertTrue(coordinator._closing.wait(timeout=2))
        finally:
            coordinator._lock.release()
            thread.join(timeout=2)
            request.join(timeout=2)
        self.assertEqual(errors, ["generation queue is full"])

    def test_shutdown_timeout_still_terminates_and_reaps_children(self):
        session = object.__new__(Session)
        session.id = "test"
        session.cfg = {"shutdown": ["shutdown"]}
        session.healthy = True
        session.ownership = None
        session.maintenance_fd = None
        session.output = None
        session.backend = mock.Mock()
        session.backend.wait.side_effect = [
            subprocess.TimeoutExpired("backend", 30),
            subprocess.TimeoutExpired("backend", 10),
            None,
        ]
        stderr = io.StringIO()
        with mock.patch("moirai.coordinator.subprocess.run",
                        side_effect=subprocess.TimeoutExpired("shutdown", 1210)), \
                contextlib.redirect_stderr(stderr):
            session.close()
        self.assertIn("session shutdown failed", stderr.getvalue())
        session.backend.terminate.assert_called_once()
        session.backend.kill.assert_called_once()
        self.assertEqual(session.backend.wait.call_count, 3)

    def test_process_registry_global_diagnostics_are_redacted(self):
        from moirai.processes import global_snapshot

        records = global_snapshot()
        self.assertTrue(all("command" not in record and "env" not in record
                            for record in records))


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
            "rwkv7-1.5b-20260805": "MOIRAE_CHAT_TEMPLATE_RWKV7",
            "devstral-2-123b-instruct-2512": "MOIRAE_CHAT_TEMPLATE_DEVSTRAL",
            "qwen3.8-27b": "MOIRAE_CHAT_TEMPLATE_QWEN3_5",
            "qwen3.5-27b": "MOIRAE_CHAT_TEMPLATE_QWEN3_5_V35",
        }
        self.assertEqual(set(CATALOG), set(model_macros))

        supported_styles = {
            "chatml", "chatml_empty_system", "chatml_no_system", "deepseek",
            "deepseek_v2", "granite_h", "falcon", "bitnet", "base", "mistral",
            "rwkv", "devstral", "qwen3_5",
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

    def test_qwen3_5_reasoning_effort_lines_match_the_frontend_header(self):
        import re

        from moirai.chat_templates import QWEN3_5_EFFORT

        header = (ROOT.parent / "ananke" / "include" / "moirae_chat_templates.h").read_text()
        for name, effort in (("XHIGH", "xhigh"), ("LOW", "low")):
            block = re.search(r"#define MOIRAE_QWEN3_5_EFFORT_%s((?:\s*\\\n\s*\"(?:[^\"\\]|\\.)*\")+|\s+\"(?:[^\"\\]|\\.)*\")"
                              % name, header)
            self.assertIsNotNone(block, name)
            text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', block.group(1)))
            self.assertEqual(text, QWEN3_5_EFFORT[effort], name)

        # The C gateway keeps the lines in one array, in the order of its REASONING_EFFORTS names.
        coord = (ROOT / "src" / "coord.c").read_text()
        table = re.search(r"QWEN3_5_EFFORT_TEXT\[REASONING_EFFORT_COUNT\] = \{(.*?)\n\};", coord, re.S).group(1)
        lines = ["".join(re.findall(r'"((?:[^"\\]|\\.)*)"', element))
                 for element in re.split(r",\n(?=\s*\(?\")", table.strip().rstrip(","))]
        self.assertEqual(lines, [QWEN3_5_EFFORT[name] for name in ("xhigh", "medium", "low")])
        names = re.search(r"#define REASONING_EFFORTS \{([^}]*)\}", (ROOT / "src" / "coord.h").read_text()).group(1)
        self.assertEqual(re.findall(r'"(\w+)"', names), list(QWEN3_5_EFFORT))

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


class GatewayHarness(unittest.TestCase):
    """Starts the Python gateway in this process, or the C binary when MOIRAI_BIN names it."""
    def active(self):
        return sorted(d for d in os.listdir(self.tmp.name)
                      if not os.path.exists(os.path.join(self.tmp.name, d, "stop")))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ownership = tempfile.TemporaryDirectory()
        self.addCleanup(self.ownership.cleanup)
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
        self.coordinator = Coordinator(models, self.tmp.name, ready_timeout=20, reply_timeout=20,
                                       ownership_root=self.ownership.name, queue_limit=0)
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
                       "ownership_root": self.ownership.name,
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

    def converse(self, text, session_id="new"):
        """One managed turn, then the conversation is released; returns its ID and its messages."""
        reply = json.loads(self.post([{"role": "user", "content": text}], moirai_session_id=session_id))
        session_id = reply["moirai_session_id"]
        request = urllib.request.Request(self.url + "/v1/moirai/sessions/" + session_id + "/release",
                                         b"{}", {"Content-Type": "application/json"})
        urllib.request.urlopen(request).close()
        record = json.loads((Path(self.ownership.name) / session_id / "conversation.json").read_text())
        return session_id, [(m["role"], m["content"]) for m in record["messages"]]


class GatewayTests(GatewayHarness):
    def test_models_and_completion(self):
        models = json.load(urllib.request.urlopen(self.url + "/v1/models"))
        self.assertEqual(models["data"][0]["id"], "fake")
        self.assertEqual(
            set(models["data"][0]["moirai"]["capabilities"]),
            {"client_tools", "mcp_orchestration", "history_memory", "compaction", "reasoning_control", "vision"})
        reply = json.loads(self.post([{"role": "user", "content": "hello"}]))
        self.assertEqual(reply["choices"][0]["message"]["content"], "echo: hello")
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")

    def test_every_response_carries_the_cors_headers_whole(self):
        """A browser page (a chat app in a web view) needs them; the C gateway once wrote only "Access-" of them."""
        with urllib.request.urlopen(self.url + "/health") as response:
            headers = {key.lower(): value for key, value in response.headers.items()}
        self.assertEqual(headers["access-control-allow-origin"], "*")
        self.assertEqual(headers["access-control-allow-headers"], "Authorization, Content-Type")
        self.assertEqual(headers["access-control-allow-methods"], "GET, POST, OPTIONS")
        self.assertFalse([key for key in headers if key.startswith("access-") and not key.startswith("access-control-")])
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps({
            "model": "fake", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], "*")
            response.read()

    def test_readiness_distinguishes_liveness_and_model_loading(self):
        health = json.load(urllib.request.urlopen(self.url + "/health"))
        self.assertEqual(health, {"status": "ok"})
        req = self.url + "/ready"
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 503)
        self.assertEqual(json.load(ctx.exception)["status"], "not_loaded")

        self.post([{"role": "user", "content": "hello"}])
        ready = json.load(urllib.request.urlopen(req))
        self.assertTrue(ready["ready"])
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["model"], "fake")

    def test_c_compatible_managed_create_current_and_release(self):
        reply = json.loads(self.post(
            [{"role": "user", "content": "managed one"}],
            moirai_session_id="new"))
        session_id = reply["moirai_session_id"]
        current = json.load(urllib.request.urlopen(
            self.url + "/v1/moirai/session"))["session"]
        self.assertEqual(current["session_id"], session_id)
        self.assertTrue(current["managed"])
        request = urllib.request.Request(
            self.url + "/v1/moirai/sessions/" + session_id + "/release",
            b"{}", {"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(json.load(response)["status"], "released")
        record_path = Path(self.ownership.name) / session_id / "conversation.json"
        if self.proc:
            record = json.loads(record_path.read_text())
            self.assertEqual(record["status"], "clean")
            self.assertEqual([m["content"] for m in record["messages"]],
                             ["managed one", "echo: managed one"])

        resumed = json.loads(self.post(
            [{"role": "user", "content": "managed two"}],
            moirai_session_id=session_id))
        self.assertEqual(resumed["moirai_session_id"], session_id)
        if self.proc:
            title = urllib.request.Request(
                self.url + "/v1/moirai/sessions/" + session_id + "/title",
                json.dumps({"title": "C managed"}).encode(),
                {"Content-Type": "application/json"})
            urllib.request.urlopen(title).close()
            release = urllib.request.Request(
                self.url + "/v1/moirai/sessions/" + session_id + "/release",
                b"{}", {"Content-Type": "application/json"})
            urllib.request.urlopen(release).close()
            from moirai.conversation import Conversation
            conversation = Conversation(
                self.ownership.name, session_id, create=False)
            try:
                self.assertEqual(conversation.data["status"], "clean")
                self.assertEqual(len(conversation.data["messages"]), 4)
            finally:
                conversation.close()
            self.assertEqual(json.loads(record_path.read_text())["title"], "C managed")
            config = json.loads(Path(self.cfg).read_text())
            config["models"]["fake"]["chat_template"] = "qwen2.5-32b"
            coordinator = Coordinator(
                config["models"], self.tmp.name, ready_timeout=20,
                reply_timeout=20, ownership_root=self.ownership.name,
                queue_limit=0)
            try:
                events = list(coordinator.generate(
                    "fake", [("user", "python continues")], session_id))
                self.assertIn("echo:", "".join(
                    value for kind, value in events if kind == "text"))
                coordinator.release(session_id)
            finally:
                coordinator.close()

    def test_a_managed_conversation_does_not_inherit_an_ordinary_sessions_history(self):
        self.post([{"role": "user", "content": "ordinary question"}])
        try:
            reply = json.loads(self.post([{"role": "user", "content": "managed question"}],
                                         moirai_session_id="new"))
        except urllib.error.HTTPError as error:    # the Python gateway asks for the ordinary session to be released
            self.assertFalse(self.proc)
            self.assertEqual(error.code, 409)
            return
        session_id = reply["moirai_session_id"]
        request = urllib.request.Request(self.url + "/v1/moirai/sessions/" + session_id + "/release",
                                         b"{}", {"Content-Type": "application/json"})
        urllib.request.urlopen(request).close()
        record = json.loads((Path(self.ownership.name) / session_id / "conversation.json").read_text())
        self.assertEqual([m["content"] for m in record["messages"]],
                         ["managed question", "echo: managed question"])

    def test_python_managed_conversation_can_resume_through_c(self):
        if not self.proc:
            self.skipTest("C handoff test")
        config = json.loads(Path(self.cfg).read_text())
        coordinator = Coordinator(
            config["models"], self.tmp.name, ready_timeout=20, reply_timeout=20,
            ownership_root=self.ownership.name, queue_limit=0)
        try:
            events = list(coordinator.generate(
                "fake", [("user", "python one")], "new"))
            session_id = next(value for kind, value in events if kind == "session")
            coordinator.release(session_id)
        finally:
            coordinator.close()
        continued = json.loads(self.post(
            [{"role": "user", "content": "C continues"}],
            moirai_session_id=session_id))
        self.assertEqual(continued["moirai_session_id"], session_id)

    def test_config_preflight_rejects_missing_executable_without_starting(self):
        config = {
            "models": {
                "broken": {
                    "session_create": ["/missing/session-create"],
                    "backend": ["/missing/backend"],
                    "input_frontend": ["/missing/input"],
                    "output_frontend": ["/missing/output"],
                    "shutdown": ["/missing/shutdown"],
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "broken session_create"):
            validate_config(config)

    def test_config_preflight_rejects_invalid_timeout_and_mcp_executable(self):
        config = {
            "ready_timeout": 0,
            "models": {
                "fake": {
                    role: [sys.executable, FAKE, role]
                    for role in (
                        "session_create", "backend", "input_frontend",
                        "output_frontend", "shutdown",
                    )
                },
            },
            "mcp_servers": {
                "local": {
                    "command": "/missing/mcp-server",
                    "allowed_tools": ["read"],
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "ready_timeout"):
            validate_config(config)
        config["ready_timeout"] = 1
        with self.assertRaisesRegex(ValueError, "MCP server local executable"):
            validate_config(config)

    def test_config_preflight_rejects_invalid_queue_limits(self):
        config = {
            "models": {
                "fake": {
                    role: [sys.executable, FAKE, role]
                    for role in (
                        "session_create", "backend", "input_frontend",
                        "output_frontend", "shutdown",
                    )
                },
            },
        }
        config["queue_limit"] = -1
        with self.assertRaisesRegex(ValueError, "queue_limit"):
            validate_config(config)
        config["queue_limit"] = 1
        config["queue_wait"] = 0
        with self.assertRaisesRegex(ValueError, "queue_wait"):
            validate_config(config)

    def test_non_loopback_config_requires_authentication_and_origins(self):
        from moirai.config import validate

        config = {
            "host": "0.0.0.0",
            "models": {
                "fake": {
                    role: [sys.executable, FAKE, role]
                    for role in (
                        "session_create", "backend", "input_frontend",
                        "output_frontend", "shutdown",
                    )
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "non-loopback host"):
            validate(config)
        config.update(auth_token_env="MOIRAI_TEST_TOKEN",
                      allowed_origins=["https://moirai.example"])
        with mock.patch.dict(os.environ, {}, clear=True), \
                self.assertRaisesRegex(ValueError, "non-empty environment value"):
            validate(config)
        with mock.patch.dict(os.environ, {"MOIRAI_TEST_TOKEN": "secret"}):
            validate(config)

    def test_authentication_and_origin_allowlist_are_enforced(self):
        if self.proc:
            self.skipTest("security boundary is Python-only")
        previous = (Handler.auth_token_env, Handler.allowed_origins)
        Handler.auth_token_env = "MOIRAI_TEST_TOKEN"
        Handler.allowed_origins = ["https://moirai.example"]
        try:
            with mock.patch.dict(os.environ, {"MOIRAI_TEST_TOKEN": "secret"}):
                req = urllib.request.Request(
                    self.url + "/health",
                    headers={"Origin": "https://evil.example"})
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    urllib.request.urlopen(req)
                self.assertEqual(denied.exception.code, 403)

                req = urllib.request.Request(
                    self.url + "/health",
                    headers={"Origin": "https://moirai.example"})
                with self.assertRaises(urllib.error.HTTPError) as unauthenticated:
                    urllib.request.urlopen(req)
                self.assertEqual(unauthenticated.exception.code, 401)

                req.add_header("Authorization", "Bearer secret")
                with urllib.request.urlopen(req) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(
                        response.headers["Access-Control-Allow-Origin"],
                        "https://moirai.example")
        finally:
            Handler.auth_token_env, Handler.allowed_origins = previous

    def test_config_check_cli_does_not_launch_model(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as config:
            cmd = lambda role: [sys.executable, FAKE, role]
            model = {role: cmd(role) for role in (
                "session_create", "backend", "input_frontend",
                "output_frontend", "shutdown",
            )}
            json.dump({
                "models": {"fake": model},
                "session_root": self.tmp.name,
                "ownership_root": self.ownership.name,
            }, config)
            config.flush()
            result = subprocess.run(
                [sys.executable, "-m", "moirai", "--config", config.name,
                 "--check-config"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("configuration is valid", result.stdout)
        self.assertEqual(self.active(), [])

    def test_qwen_configuration_passes_preflight(self):
        from moirai import paths
        from moirai.config import load

        # The example configuration's ~/.moirae is the suite's tree: under $MYTH_OF_ER_HOME when that is set.
        if not os.path.exists(paths.expand("~/.moirae/bin/qwen2.5/qwen_session_create")):
            self.skipTest("Moirae Qwen executables are not installed")
        config = load(ROOT / "moirai.qwen.json")
        self.assertIn("granite-4.0-h-small-q4", config["models"])
        self.assertEqual(self.active(), [])

    def test_busy_coordinator_rejects_concurrent_gateway_request(self):
        if self.proc:
            self.skipTest("concurrency policy is Python-only")
        replies, errors = [], []
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_HOLD_REPLY": "1"}):
            thread = threading.Thread(target=lambda: replies.append(
                self.post([{"role": "user", "content": "first"}])))
            thread.start()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                sessions = list(Path(self.tmp.name).iterdir())
                if sessions and (sessions[0] / "waiting").exists():
                    break
                time.sleep(0.05)
            else:
                self.fail("generation did not reach the hold point")
            try:
                self.post([{"role": "user", "content": "second"}])
            except urllib.error.HTTPError as exc:
                errors.append((exc.code, exc.headers.get("Retry-After")))
                readiness = json.load(urllib.request.urlopen(
                    self.url + "/ready?model=fake"))
                self.assertTrue(readiness["ready"])
                self.assertEqual(readiness["status"], "generating")
            finally:
                (sessions[0] / "release").touch()
            thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [(429, "1")])
        self.assertEqual(len(replies), 1)
        self.assertIn("echo: first", replies[0])
        metrics = json.load(urllib.request.urlopen(
            self.url + "/v1/moirai/metrics"))["metrics"]
        self.assertEqual(metrics["busy_rejections"], 1)
        self.assertEqual(metrics["generations_started"], 1)
        self.assertEqual(metrics["active_generations"], 0)
        self.assertEqual(metrics["first_events"], 1)
        self.assertEqual(metrics["engine_sessions_started"], 1)
        self.assertGreater(metrics["model_input_bytes_total"], 0)
        self.assertGreater(metrics["generation_seconds_total"], 0)
        self.assertGreaterEqual(metrics["generation_seconds_max"], 0)
        self.assertGreaterEqual(metrics["first_event_seconds_total"], 0)

    def test_generation_queue_waits_and_reports_queue_metrics(self):
        if self.proc:
            self.skipTest("queue policy is Python-only")
        self.coordinator._queue_limit = 1
        replies = []
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_HOLD_REPLY": "1"}):
            first = threading.Thread(target=lambda: replies.append(
                self.post([{"role": "user", "content": "first"}])))
            first.start()
            deadline = time.monotonic() + 10
            sessions = []
            while time.monotonic() < deadline:
                sessions = list(Path(self.tmp.name).iterdir())
                if sessions and (sessions[0] / "waiting").exists():
                    break
                time.sleep(0.05)
            second = threading.Thread(target=lambda: replies.append(
                self.post([{"role": "user", "content": "second"}])))
            second.start()
            time.sleep(0.2)
            self.assertTrue(second.is_alive())
            queued = json.load(urllib.request.urlopen(
                self.url + "/v1/moirai/metrics"))["metrics"]
            self.assertEqual(queued["queued_requests"], 1)
            (sessions[0] / "release").touch()
            first.join(timeout=10)
            deadline = time.monotonic() + 10
            while second.is_alive() and time.monotonic() < deadline:
                for directory in Path(self.tmp.name).iterdir():
                    if (directory / "waiting").exists():
                        (directory / "release").touch()
                time.sleep(0.05)
            second.join(timeout=2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(len(replies), 2)
        final = json.load(urllib.request.urlopen(
            self.url + "/v1/moirai/metrics"))["metrics"]
        self.assertEqual(final["queued_requests"], 0)
        self.assertEqual(final["generations_started"], 2)

    def test_generation_queue_timeout_and_cancellation_are_bounded(self):
        coordinator = Coordinator(
            {"fake": {}}, queue_limit=1, queue_wait=0.05)
        coordinator._lock.acquire()
        errors = []
        try:
            thread = threading.Thread(target=lambda: errors.append(
                _capture_engine_error(coordinator)))
            thread.start()
            thread.join(timeout=1)
        finally:
            coordinator._lock.release()
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, ["generation queue wait expired"])
        self.assertEqual(coordinator.metrics()["queue_timeouts"], 1)

        cancelled = []
        coordinator._queue_wait = 1
        coordinator._lock.acquire()
        try:
            thread = threading.Thread(target=lambda: cancelled.append(
                _capture_engine_error(coordinator, lambda: True)))
            thread.start()
            thread.join(timeout=1)
        finally:
            coordinator._lock.release()
        self.assertEqual(cancelled, ["request was cancelled while queued"])
        self.assertEqual(coordinator.metrics()["queue_cancelled"], 1)

    def test_oversized_client_tool_result_is_rejected_without_session_change(self):
        if self.proc:
            self.skipTest("tool protocol is Python gateway")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([
                {"role": "tool", "tool_call_id": "call_test",
                 "content": "x" * (256 * 1024)},
            ], tools=[{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object"},
                },
            }])
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("256 KiB", ctx.exception.read().decode())
        self.assertEqual(self.active(), [])

    def test_oversized_chat_request_is_rejected_before_parsing(self):
        if self.proc:
            self.skipTest("Python request limit uses HTTP 400")
        with socket.create_connection(
                ("127.0.0.1", self.server.server_port), timeout=5) as client:
            client.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 33554433\r\n\r\n")
            client.shutdown(socket.SHUT_WR)
            chunks = []
            while chunk := client.recv(4096):
                chunks.append(chunk)
            response = b"".join(chunks)
        self.assertIn(b" 400 ", response)
        self.assertIn(b"32 MiB", response)
        self.assertEqual(self.active(), [])

    def test_stream_disconnect_drains_all_generation_events(self):
        if self.proc:
            self.skipTest("disconnect metrics are Python-only")
        consumed = []

        def events():
            consumed.append("text")
            yield "first", None
            consumed.append("end")
            yield "", "ETX"

        handler = object.__new__(Handler)
        handler._stream_headers = mock.Mock()
        handler.end_headers = mock.Mock()
        handler.wfile = mock.Mock()
        handler.wfile.write.side_effect = BrokenPipeError()
        handler.close_connection = False

        handler._stream("fake", events())

        self.assertEqual(consumed, ["text", "end"])
        self.assertTrue(handler.close_connection)
        handler.wfile.write.assert_called_once()
        self.assertEqual(self.coordinator.metrics()["disconnects_drained"], 1)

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
        if self.proc:
            self.skipTest("process diagnostics are Python-only")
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

        active = [record for record in self.coordinator.process_diagnostics()
                  if record["running"]]
        self.assertEqual(len(active), 2)

    def test_client_owned_tool_call_and_result_round_trip(self):
        if self.proc:
            self.skipTest("tool protocol is Python gateway")
        self.coordinator.models["granite"] = dict(
            self.coordinator.models["fake"], chat_template="granite-4.0-h-small",
            history_memory={"provider": "native"})
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_CLIENT_TOOL": "1"}):
            reply = json.loads(self.post(
                [{"role": "user", "content": "inspect README"}],
                model="granite", moirai_session_id="new", tools=tools,
                tool_choice="auto"))
            choice = reply["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertIsNone(choice["message"]["content"])
            self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"],
                             "read_file")
            call_id = choice["message"]["tool_calls"][0]["id"]
            session_id = reply["moirai_session_id"]
            continued = json.loads(self.post([
                {"role": "tool", "tool_call_id": call_id,
                 "content": "README contents"}],
                model="granite", moirai_session_id=session_id, tools=tools))
            self.assertEqual(continued["choices"][0]["finish_reason"], "stop")
            self.assertNotIn("tool_calls", continued["choices"][0]["message"])

    def test_non_managed_continue_tool_round_trip_reuses_session(self):
        if self.proc:
            self.skipTest("tool protocol is Python gateway")
        self.coordinator.models["granite"] = dict(
            self.coordinator.models["fake"], chat_template="granite-4.0-h-small")
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_CLIENT_TOOL": "1"}):
            first_messages = [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Summarize README.md"},
            ]
            reply = json.loads(self.post(
                first_messages, model="granite", tools=tools, tool_choice="auto",
                stream=False))
            call = reply["choices"][0]["message"]["tool_calls"][0]
            session_before = self.active()
            continuation = first_messages + [{
                "role": "assistant",
                "content": None,
                "tool_calls": [call],
            }, {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "# Myth of Er",
            }]
            continued = json.loads(self.post(
                continuation, model="granite", tools=tools, tool_choice="auto",
                stream=False))

        self.assertEqual(reply["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(continued["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", continued["choices"][0]["message"])
        self.assertIn("echo:", continued["choices"][0]["message"]["content"])
        self.assertEqual(self.active(), session_before)
        engine_log = (Path(self.tmp.name) / session_before[0] / "log").read_text()
        self.assertIn("<tool_response>", engine_log)
        self.assertIn(call["id"], engine_log)

    def test_client_tools_are_validated_and_never_executed_by_moirai(self):
        for invalid in (
                {"type": "other"},
                {"type": "function", "function": {"name": "", "parameters": {}}},
                {"type": "function", "function": {"name": "x", "parameters": []}}):
            with self.subTest(tool=invalid), self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post([{"role": "user", "content": "hello"}],
                          tools=[invalid])
            self.assertEqual(ctx.exception.code, 400)

    def test_malformed_client_tool_output_redacts_payload_and_recovers(self):
        if self.proc:
            self.skipTest("tool protocol is Python gateway")
        self.coordinator.models["granite"] = dict(
            self.coordinator.models["fake"], chat_template="granite-4.0-h-small")
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object"},
            },
        }]
        env = {
            "FAKE_MOIRAE_CLIENT_TOOL": "1",
            "FAKE_MOIRAE_MALFORMED_CLIENT_TOOL": "1",
        }
        with mock.patch.dict(os.environ, env):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post(
                    [{"role": "user", "content": "inspect README"}],
                    model="granite", tools=tools)
        self.assertEqual(ctx.exception.code, 502)
        body = ctx.exception.read().decode()
        self.assertIn("invalid client tool request", body)
        self.assertNotIn("token-secret", body)
        self.assertEqual(self.active(), [])

        reply = json.loads(self.post(
            [{"role": "user", "content": "hello"}], model="granite"))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.assertIn("echo:", reply["choices"][0]["message"]["content"])

    def test_client_owned_tool_call_streaming_shape(self):
        if self.proc:
            self.skipTest("tool protocol is Python gateway")
        self.coordinator.models["granite"] = dict(
            self.coordinator.models["fake"], chat_template="granite-4.0-h-small")
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_CLIENT_TOOL": "1"}):
            raw = self.post(
                [{"role": "user", "content": "inspect README"}],
                model="granite", stream=True, moirai_session_id="new", tools=tools)
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        chunks = [json.loads(line) for line in lines[:-1]]
        calls = [
            chunk for chunk in chunks
            if chunk["choices"][0]["delta"].get("tool_calls")
        ]
        finishes = [
            chunk["choices"][0]["finish_reason"] for chunk in chunks
            if chunk["choices"][0]["finish_reason"] is not None
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["choices"][0]["delta"]["tool_calls"][0]
                         ["function"]["name"], "read_file")
        self.assertEqual(finishes, ["tool_calls"])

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

    def test_managed_history_tool_streaming_and_reuse(self):
        if self.proc:
            self.skipTest("model-driven history is Python-only")
        model = "granite"
        self.coordinator.models[model] = dict(
            self.coordinator.models["fake"], chat_template="granite-4.0-h-small",
            history_memory={"model_dir": "local-model", "provider": "native",
                            "native_bin": "minilm-bin",
                            "native_weights": "minilm-weights"})
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_HISTORY_TOOL": "1"}), \
                mock.patch("moirai.history_memory.update_index") as update, \
                mock.patch("moirai.history_memory.search", return_value={
                    "results": [{"excerpt": "old fact"}], "content_notice": "untrusted"}) as search:
            raw = self.post([{"role": "user", "content": "request history"}],
                            model=model, stream=True, moirai_session_id="new")
            lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
            self.assertEqual(lines[-1], "[DONE]")
            chunks = [json.loads(line) for line in lines[:-1]]
            answer = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
            self.assertEqual(answer, "remembered answer")
            search.assert_called_once()
            self.assertEqual(search.call_args.args[-1], "old fact")
            session = self.coordinator.current()["session_id"]
            directory = Path(self.tmp.name) / self.coordinator.current()["engine_session_id"]
            processes = self.coordinator.current()["processes"]
            self.assertEqual({process["role"] for process in processes},
                             {"backend", "output_frontend"})
            self.assertTrue(all(process["running"] for process in processes))
            self.assertIn("free_percent", self.coordinator.current()["memory"])
            self.assertEqual((directory / "input_modes").read_text(), "raw\nraw\n")
            conversation = json.loads((Path(self.ownership.name) / session /
                                       "conversation.json").read_text())
            self.assertEqual([message["content"] for message in conversation["messages"]],
                             ["request history", "remembered answer"])
            self.assertEqual(conversation["messages"][-1]["tool_events"][0]["arguments"],
                             {"query": "old fact"})
            self.assertEqual(conversation["messages"][-1]["tool_events"][0]["result"]["results"],
                             [{"excerpt": "old fact"}])
            self.assertEqual(update.call_count, 2)
            self.post([{"role": "user", "content": "hello"}],
                      model=model, moirai_session_id=session)
            self.assertEqual(self.coordinator.current()["session_id"], session)
            self.assertEqual((directory / "input_modes").read_text(), "raw\nraw\nraw\n")
            self.coordinator.release(session)
            self.post([{"role": "user", "content": "hello again"}],
                      model=model, moirai_session_id=session)
            self.assertEqual(self.coordinator.current()["engine_session_id"], directory.name)
            self.assertEqual((directory / "input_modes").read_text(), "raw\nraw\nraw\nraw\n")

    def test_history_memory_warning_is_visible(self):
        if self.proc:
            self.skipTest("model-driven history is Python-only")
        model = "granite"
        self.coordinator.models[model] = dict(
            self.coordinator.models["fake"], chat_template="granite-4.0-h-small",
            history_memory={"model_dir": "local-model", "provider": "native",
                            "native_bin": "minilm-bin",
                            "native_weights": "minilm-weights"})
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_HISTORY_TOOL": "1"}), \
                mock.patch("moirai.history_memory.update_index",
                           side_effect=RuntimeError("index unavailable")), \
                mock.patch("moirai.history_memory.search") as search:
            reply = json.loads(self.post([{"role": "user", "content": "request history"}],
                                         model=model, moirai_session_id="new"))
            answer = reply["choices"][0]["message"]["content"]
            self.assertIn("[Memory warning: history retrieval failed: index unavailable]", answer)
            self.assertIn("[Memory warning: history indexing failed: index unavailable]", answer)
            self.assertIn("remembered answer", answer)
            search.assert_not_called()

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


class DefaultSystemTests(GatewayHarness):
    """MOIRAI_DEFAULT_SYSTEM_FILE, which the ananke dashboard sets, opens each new managed conversation."""

    def setUp(self):
        self.prompts = tempfile.TemporaryDirectory()
        self.addCleanup(self.prompts.cleanup)
        self.prompt = Path(self.prompts.name) / "system.txt"
        patcher = mock.patch.dict(os.environ, {"MOIRAI_DEFAULT_SYSTEM_FILE": str(self.prompt)})
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()

    def test_the_prompt_is_copied_into_a_new_conversation_only(self):
        self.prompt.write_text("  Answer in one word.\n\n", encoding="utf-8")
        first, messages = self.converse("one")
        self.assertEqual(messages[:2], [("system", "Answer in one word."), ("user", "one")])
        self.assertIn("[system]\nanswer in one word.\n\n[user]\none", messages[2][1].lower())    # the engine got it
        self.prompt.write_text("Answer in French.", encoding="utf-8")
        _, other = self.converse("two")
        self.assertEqual(other[0], ("system", "Answer in French."))
        _, again = self.converse("three", first)
        self.assertEqual(again[0], ("system", "Answer in one word."))     # a conversation keeps its own
        self.assertEqual(len(again), 5)

    def test_no_prompt_changes_nothing(self):
        for content in (None, "", " \n\t "):
            if content is None:
                self.prompt.unlink(missing_ok=True)
            else:
                self.prompt.write_text(content)
            self.assertEqual(self.converse("hello")[1][0], ("user", "hello"))

    def test_unusable_prompt_is_ignored(self):
        self.prompt.write_bytes(b"\xff\xfe not utf-8")
        self.assertEqual(self.converse("hello")[1][0], ("user", "hello"))
        self.prompt.write_bytes(b"x" * (64 * 1024 + 1))
        self.assertEqual(self.converse("hello")[1][0], ("user", "hello"))
        self.prompt.write_bytes(b"x" * (64 * 1024))
        self.assertEqual(len(self.converse("hello")[1][0][1]), 64 * 1024)

    def test_a_plain_request_is_not_given_the_prompt(self):
        self.prompt.write_text("Answer in one word.")
        reply = json.loads(self.post([{"role": "user", "content": "plain"}]))
        self.assertEqual(reply["choices"][0]["message"]["content"], "echo: plain")
        self.assertNotIn("moirai_session_id", reply)


class DashboardEditTests(GatewayHarness):
    """The ananke dashboard edits the system prompt of a conversation that no gateway has open."""

    def test_an_edited_conversation_is_replayed_with_the_new_prompt(self):
        sys.path.insert(0, str(ROOT.parent / "ananke" / "tools"))
        from dashboard import sessions
        from moirai.conversation import Conversation
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        os.symlink(self.ownership.name, os.path.join(tree.name, "session"))   # <moirai tree>/session
        if not self.proc:    # the Python gateway replays only the templates it can reproduce
            self.coordinator.models["fake"]["chat_template"] = "qwen2.5-32b"
        first, _ = self.converse("one")
        self.assertTrue(sessions.set_system(tree.name, first, "Reply in Latin."))
        conversation = Conversation(self.ownership.name, first)    # the gateway's own validation accepts it
        try:
            self.assertEqual(conversation.messages()[0], ("system", "Reply in Latin."))
            self.assertEqual(conversation.data["links"][0]["digest"], None)
        finally:
            conversation.close()
        _, after = self.converse("two", first)
        self.assertEqual([role for role, _ in after], ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(after[0], ("system", "Reply in Latin."))
        # the engine was given the whole conversation, the new prompt in it, not just the new question
        self.assertIn("reply in latin.", after[4][1].lower())
        self.assertIn("one", after[4][1])

    def test_an_imported_conversation_continues_by_replay(self):
        sys.path.insert(0, str(ROOT.parent / "ananke" / "tools"))
        from dashboard import transfer
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        os.symlink(self.ownership.name, os.path.join(tree.name, "session"))
        if not self.proc:
            self.coordinator.models["fake"]["chat_template"] = "qwen2.5-32b"
        first, _ = self.converse("one")
        bundle = os.path.join(tree.name, "bundle")
        summary = transfer.export_installation("default", tree.name, tree.name + "-none", bundle,
                                               contents=("conversations",))
        self.assertEqual(summary["conversations"], 1)
        source = tempfile.TemporaryDirectory(dir="/tmp")    # a short path: the clone's sockets live under it
        self.addCleanup(source.cleanup)
        os.makedirs(os.path.join(source.name, "moirai", "bin"))
        os.makedirs(os.path.join(source.name, "moirae", "bin"))
        home = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(home.cleanup)
        destination = os.path.join(home.name, "moved")
        with mock.patch.dict(os.environ, {"ANANKE_HOME": os.path.join(home.name, "ananke")}):
            transfer.import_bundle(bundle, "moved", destination, os.path.join(source.name, "moirae"),
                                   os.path.join(source.name, "moirai"))
        # The imported tree's session directory is what a gateway on the other Mac would be given.
        shutil.rmtree(os.path.join(self.ownership.name, first))
        shutil.copytree(os.path.join(destination, "moirai", "session", first),
                        os.path.join(self.ownership.name, first))
        _, after = self.converse("two", first)
        self.assertEqual([role for role, _ in after][-4:], ["user", "assistant", "user", "assistant"])
        self.assertIn("one", after[-1][1])    # replayed whole: the engine saw the first question again

    def test_a_conversation_that_is_open_cannot_be_edited(self):
        sys.path.insert(0, str(ROOT.parent / "ananke" / "tools"))
        from dashboard import sessions
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        os.symlink(self.ownership.name, os.path.join(tree.name, "session"))
        reply = json.loads(self.post([{"role": "user", "content": "open"}], moirai_session_id="new"))
        with self.assertRaises(sessions.SessionError):
            sessions.set_system(tree.name, reply["moirai_session_id"], "Too late.")
        listed = sessions.conversations(tree.name)
        self.assertEqual([(c["active"], c["editable"]) for c in listed], [(True, False)])


if __name__ == "__main__":
    unittest.main()
