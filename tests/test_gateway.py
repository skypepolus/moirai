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
from moirai.coordinator import Coordinator  # noqa: E402
from moirai.server import Handler  # noqa: E402

FAKE = str(ROOT / "tests" / "fake_moirae.py")


class WireTests(unittest.TestCase):
    def test_encode_escapes_non_text(self):
        self.assertEqual(wire.encode_message("hi\n\x03é"),
                         b"\x02\x1ehi\n\x1a\x1f\\x03\x1a\x1e\xc3\xa9\x1a\x03")

    def test_parser_handles_split_input_and_escapes(self):
        parser = wire.ReplyParser()
        events = []
        for chunk in (b"\x01\x02\x1eh\xc3", b"\xa9\x1a\x1f\\x21\x1a\x1dthink\x1a\x1e", b"x\x1a\x17"):
            events += list(parser.feed(chunk))
        self.assertEqual(events, [("ready",), ("begin",), ("text", "hé"), ("text", "!"),
                                  ("control", "think"), ("text", "x"), ("end", "ETB")])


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
        models = {"fake": {r: cmd(r) for r in ("session_create", "backend", "shutdown")}}
        models["fake"]["input_frontend"] = cmd("input")
        models["fake"]["output_frontend"] = cmd("output")
        self.coordinator = Coordinator(models, self.tmp.name, ready_timeout=20, reply_timeout=20)
        Handler.coordinator, Handler.default_model = self.coordinator, "fake"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def start_binary(self, binary):
        cmd = lambda role: [sys.executable, FAKE, role]
        fake = {r: cmd(r) for r in ("session_create", "backend", "shutdown")}
        fake["input_frontend"], fake["output_frontend"] = cmd("input"), cmd("output")
        cfg = os.path.join(self.tmp.name + ".json")
        with open(cfg, "w") as f:
            json.dump({"models": {"fake": fake}, "session_root": self.tmp.name,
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

    def post(self, messages, **extra):
        body = json.dumps(dict(model="fake", messages=messages, **extra)).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30).read().decode()

    def test_models_and_completion(self):
        models = json.load(urllib.request.urlopen(self.url + "/v1/models"))
        self.assertEqual(models["data"][0]["id"], "fake")
        reply = json.loads(self.post([{"role": "user", "content": "hello"}]))
        self.assertEqual(reply["choices"][0]["message"]["content"], "echo: hello")
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")

    def test_streaming_and_session_reuse(self):
        raw = self.post([{"role": "user", "content": "one"}], stream=True)
        lines = [l[6:] for l in raw.splitlines() if l.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        deltas = [json.loads(l)["choices"][0]["delta"].get("content", "") for l in lines[:-1]]
        self.assertEqual("".join(deltas), "echo: one")
        first = self.active()
        self.assertEqual(len(first), 1)
        self.post([{"role": "user", "content": "one"}, {"role": "assistant", "content": "x"},
                   {"role": "user", "content": "two"}])
        self.assertEqual(self.active(), first)
        self.post([{"role": "user", "content": "unrelated"}])
        self.assertEqual(len(self.active()), 1)
        self.assertNotEqual(self.active(), first)

    def test_rejects_non_user_last_message(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "assistant", "content": "hi"}])
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
