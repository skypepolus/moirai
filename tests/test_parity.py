"""Deterministic Python/C gateway parity fixtures for the supported core."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "fake_moirae.py"
C_GATEWAY = ROOT / "build" / "moirai"


SCENARIOS = [
    {
        "name": "ordinary",
        "payload": {"messages": [{"role": "user", "content": "hello"}]},
    },
    {
        "name": "streaming",
        "payload": {
            "messages": [{"role": "user", "content": "stream this"}],
            "stream": True,
        },
    },
    {
        "name": "text_parts",
        "payload": {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "split "},
                {"type": "text", "text": "content"},
            ]}],
        },
    },
]


class GatewayFixture:
    def __init__(self, implementation, env=None, chat_template=None):
        self.implementation = implementation
        self.env = dict(os.environ)
        self.env.update(env or {})
        self.directory = tempfile.TemporaryDirectory(prefix="moirai-parity-")
        self.root = Path(self.directory.name)
        sessions = self.root / "sessions"
        sessions.mkdir()
        self.env["FAKE_MOIRAE_ROOT"] = str(sessions)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = lambda role: [sys.executable, str(FAKE), role]
        model = {role: command(role) for role in (
            "session_create", "backend", "shutdown",
        )}
        model["input_frontend"] = command("input")
        model["output_frontend"] = command("output")
        if chat_template:
            model["chat_template"] = chat_template
        config = {
            "models": {"fake": model},
            "session_root": str(sessions),
            "ownership_root": str(self.root / "ownership"),
            "ready_timeout": 20,
            "reply_timeout": 20,
            "queue_limit": 0,
        }
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config))
        if implementation == "python":
            launch = [sys.executable, "-m", "moirai"]
        elif implementation == "c":
            if not C_GATEWAY.exists():
                raise unittest.SkipTest("C gateway is not built")
            launch = [str(C_GATEWAY)]
        else:
            raise AssertionError("unknown implementation")
        self.process = subprocess.Popen(
            launch + ["--config", str(config_path), "--port", str(port)],
            cwd=ROOT, env=self.env, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE)
        self.url = "http://127.0.0.1:%d" % port
        self._wait_ready()

    def _wait_ready(self):
        for _ in range(100):
            if self.process.poll() is not None:
                detail = self.process.stderr.read().decode("utf-8", "replace")
                raise AssertionError("%s gateway exited: %s" % (
                    self.implementation, detail))
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1).close()
                return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("%s gateway did not start" % self.implementation)

    def close(self):
        if self.process.stderr:
            self.process.stderr.close()
        self.process.terminate()
        self.process.wait(timeout=30)
        self.directory.cleanup()

    def run(self, payload):
        body = dict(payload)
        body.setdefault("model", "fake")
        request = urllib.request.Request(
            self.url + "/v1/chat/completions",
            json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            raw = urllib.request.urlopen(request, timeout=30).read().decode()
        except urllib.error.HTTPError as exc:
            return {"status": exc.code, "body": _normalize_json(exc.read().decode())}
        if payload.get("stream"):
            chunks = []
            for line in raw.splitlines():
                if not line.startswith("data: "):
                    continue
                value = line[6:]
                if value == "[DONE]":
                    chunks.append({"done": True})
                else:
                    chunks.append(_normalize_chunk(json.loads(value)))
            return {"status": 200, "body": chunks}
        return {"status": 200, "body": _normalize_json(raw)}

    def state(self):
        sessions = self.root / "sessions"
        result = []
        for directory in sorted(sessions.iterdir()):
            if (directory / "stop").exists():
                continue
            result.append({
                "input_modes": (directory / "input_modes").read_text().splitlines()
                if (directory / "input_modes").exists() else [],
                "input_frames": (directory / "input_frames").read_bytes().hex()
                if (directory / "input_frames").exists() else "",
            })
        return result


def _normalize_json(raw):
    value = json.loads(raw)
    value.pop("id", None)
    value.pop("created", None)
    return value


def _normalize_chunk(value):
    value.pop("id", None)
    value.pop("created", None)
    return value


class ParityTests(unittest.TestCase):
    def _results(self, payload, env=None, chat_template=None):
        results = []
        for implementation in ("python", "c"):
            fixture = GatewayFixture(implementation, env, chat_template)
            try:
                result = fixture.run(payload)
                result["state"] = fixture.state()
                results.append(result)
            finally:
                fixture.close()
        return results

    def test_core_chat_fixtures_match(self):
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario["name"]):
                python, c = self._results(scenario["payload"])
                self.assertEqual(c, python)

    def test_length_finish_fixture_matches(self):
        python, c = self._results(
            SCENARIOS[1]["payload"], {"FAKE_MOIRAE_REPLY_ETB": "1"})
        self.assertEqual(c, python)
        self.assertEqual(c["body"][-2]["choices"][0]["finish_reason"], "length")

    def test_backend_failure_fixture_matches(self):
        python, c = self._results(
            SCENARIOS[0]["payload"], {"FAKE_MOIRAE_REPLY_FAIL": "1"})
        self.assertEqual(c, python)
        self.assertEqual(c["status"], 502)

    def test_catalog_frames_and_exact_reuse_match(self):
        for template in ("qwen2.5-32b", "granite-4.0-h-small"):
            fixtures = []
            try:
                for implementation in ("python", "c"):
                    fixture = GatewayFixture(
                        implementation, chat_template=template)
                    fixtures.append(fixture)
                    first = fixture.run({
                        "messages": [{"role": "user", "content": "first"}],
                    })
                    second = fixture.run({
                        "messages": [
                            {"role": "user", "content": "first"},
                            {"role": "assistant", "content":
                             first["body"]["choices"][0]["message"]["content"]},
                            {"role": "user", "content": "second"},
                        ],
                    })
                    normalized = {"first": first, "second": second,
                                  "state": fixture.state()}
                    if implementation == "python":
                        expected = normalized
                    else:
                        actual = normalized
                with self.subTest(template=template):
                    self.assertEqual(actual, expected)
                    self.assertEqual(actual["state"][0]["input_modes"],
                                     ["raw", "normal"])
            finally:
                for fixture in fixtures:
                    fixture.close()


if __name__ == "__main__":
    unittest.main()
