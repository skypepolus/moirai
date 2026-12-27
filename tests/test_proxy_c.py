"""The C OpenAI proxy MVP, checked against the Python proxy and the native C/Python gateways."""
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

from tests.test_parity import GatewayFixture, ROOT, SCENARIOS


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(url, path="", body=None, headers=None, method=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    raw = urllib.request.Request(
        url + path, data, dict({"Content-Type": "application/json"}, **(headers or {})), method=method)
    try:
        with urllib.request.urlopen(raw, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        try:
            return error.code, dict(error.headers), error.read()
        finally:
            error.close()


def receive_all(peer):
    chunks = []
    while True:
        chunk = peer.recv(65536)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


class Stack:
    def __init__(self, test, implementation="python", env=None, args=(), process_env=None,
                 **fixture_options):
        self.fixture = GatewayFixture(implementation, env or {}, **fixture_options)
        test.addCleanup(self.fixture.close)
        self.port = free_port()
        self.url = "http://127.0.0.1:%d" % self.port
        self.process = subprocess.Popen(
            [str(ROOT / "build" / "moirai-proxy"), "--socket", self.fixture.socket,
             "--port", str(self.port), "--stateless", "unmanaged", *args],
            cwd=ROOT, env=dict(os.environ, **(process_env or {})),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        test.addCleanup(self.close)
        for _ in range(100):
            if self.process.poll() is not None:
                raise AssertionError("the C proxy exited: " + self.process.stderr.read().decode())
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=.2).close()
                return
            except OSError:
                time.sleep(.05)
        raise AssertionError("the C proxy did not start")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.process.stderr.close()

    def chat(self, body):
        status, headers, raw = request(self.url, "/v1/chat/completions", body)
        if body.get("stream"):
            if status != 200:
                return status, headers, json.loads(raw)
            chunks = []
            for line in raw.decode().splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:]))
            return status, headers, chunks
        return status, headers, json.loads(raw)


class CProxyTests(unittest.TestCase):
    def test_python_state_continues_in_the_c_proxy(self):
        fixture = GatewayFixture("c", {})
        self.addCleanup(fixture.close)
        port = free_port()
        url = "http://127.0.0.1:%d" % port
        python = subprocess.Popen(
            ["python3", "-m", "moirai.proxy", "--socket", fixture.socket, "--port", str(port),
             "--stateless", "managed"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(lambda: (python.poll() is not None or python.terminate(),
                                 python.wait(timeout=10), python.stderr.close()))
        for _ in range(100):
            try:
                request(url, "/health")
                break
            except OSError:
                time.sleep(.05)
        status, headers, raw = request(url, "/v1/chat/completions", {
            "model": "fake", "messages": [{"role": "user", "content": "from python"}]})
        self.assertEqual(status, 200)
        reply = json.loads(raw)["choices"][0]["message"]
        session = headers["X-Moirai-Session-Id"]
        python.terminate()
        python.wait(timeout=10)
        cproxy = subprocess.Popen(
            [str(ROOT / "build" / "moirai-proxy"), "--socket", fixture.socket, "--port", str(port),
             "--stateless", "managed"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(lambda: (cproxy.poll() is not None or cproxy.terminate(),
                                 cproxy.wait(timeout=10), cproxy.stderr.close()))
        for _ in range(100):
            try:
                request(url, "/health")
                break
            except OSError:
                time.sleep(.05)
        status, headers, raw = request(url, "/v1/chat/completions", {
            "model": "fake", "messages": [
                {"role": "user", "content": "from python"}, reply,
                {"role": "user", "content": "continued in C"}]})
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Moirai-Session-Id"], session)

    def test_tool_argument_key_order_is_canonical_for_mapping(self):
        call = {
            "id": "call_1", "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"x\",\"mode\":\"r\"}"}
        }
        stack = Stack(self, "c", {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([
            "<function=read_file>\n<parameter=path>\nx\n</parameter>\n"
            "<parameter=mode>\nr\n</parameter>\n</function>"
        ])},
                      args=("--stateless", "managed"))
        first = {
            "model": "qwen", "messages": [{"role": "user", "content": "read"}],
            "tools": [{"type": "function", "function": {
                "name": "read_file", "parameters": {"type": "object"}}}]
        }
        status, headers, reply = stack.chat(first)
        self.assertEqual(status, 200)
        session = headers["X-Moirai-Session-Id"]
        assistant = reply["choices"][0]["message"]
        assistant["tool_calls"][0]["function"]["arguments"] = "{\"mode\":\"r\",\"path\":\"x\"}"
        status, again, _ = stack.chat({
            **first, "messages": first["messages"] + [assistant, {
                "role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": "x"}]
        })
        self.assertEqual(status, 200)
        self.assertEqual(again["X-Moirai-Session-Id"], session)

    def test_reasoning_field_uses_the_delivered_message_for_mapping(self):
        stack = Stack(self, "c", args=("--stateless", "managed", "--reasoning", "field"))
        first = {"model": "qwen", "messages": [{"role": "user", "content": "think"}]}
        status, headers, reply = stack.chat(first)
        self.assertEqual(status, 200)
        session = headers["X-Moirai-Session-Id"]
        message = reply["choices"][0]["message"]
        self.assertIn("reasoning_content", message)
        status, again, _ = stack.chat({
            **first, "messages": first["messages"] + [message,
                {"role": "user", "content": "again"}]
        })
        self.assertEqual(status, 200)
        self.assertEqual(again["X-Moirai-Session-Id"], session)

    def test_invalid_client_tool_output_is_non_retryable(self):
        call = ("<function=read_file>\n"
                "<parameter=path>\nREADME.md\n</parameter>\n</function>")
        stack = Stack(self, "c", {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([call] * 9)})
        status, _, reply = stack.chat({
            "model": "qwen",
            "tools": [{"type": "function", "function": {
                "name": "read_file", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": "read it"}],
        })
        self.assertEqual(status, 422)
        self.assertEqual(reply["error"]["code"], "invalid_tool_output")
        self.assertIn("too many tool calls", reply["error"]["message"])
        status, _, chunks = stack.chat({
            "model": "qwen",
            "tools": [{"type": "function", "function": {
                "name": "read_file", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": "read it"}],
            "stream": True,
        })
        if status == 200:
            errors = [chunk["error"] for chunk in chunks if "error" in chunk]
            self.assertEqual(errors[0]["code"], "invalid_tool_output")
        else:
            self.assertEqual(status, 422)
            self.assertEqual(chunks["error"]["code"], "invalid_tool_output")

    def test_client_tool_loops_send_low_reasoning_to_the_gateway(self):
        stack = Stack(self, "c")
        payload = {
            "model": "qwen",
            "tools": [{"type": "function", "function": {
                "name": "read_file", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": "read it"}],
        }
        status, _, _ = stack.chat(payload)
        self.assertEqual(status, 200)
        [state] = stack.fixture.state()
        frames = bytes.fromhex(state["input_frames"])
        self.assertIn(b"Reasoning effort is set to low.", frames)
        self.assertNotIn(b"Reasoning effort is set to xhigh.", frames)

    def test_scenario_replies_match_the_python_proxy(self):
        stack = Stack(self)
        for scenario in SCENARIOS:
            if scenario["payload"].get("stream"):
                continue
            with self.subTest(scenario=scenario["name"]):
                expected = stack.fixture.run(scenario["payload"])
                actual_status, _, actual = request(
                    stack.url, "/v1/chat/completions", scenario["payload"])
                self.assertEqual(actual_status, expected["status"])
                self.assertEqual(json.loads(actual)["choices"][0]["message"],
                                 expected["body"]["choices"][0]["message"])

    def test_health_models_and_readiness_match_the_python_proxy(self):
        stack = Stack(self)
        self.assertEqual(request(stack.url, "/health")[0], 200)
        c_status, _, c_raw = request(stack.url, "/v1/models")
        p_status, _, p_raw = request(stack.fixture.url, "/v1/models")
        self.assertEqual((c_status, p_status), (200, 200))
        strip = lambda raw: [(item["id"], item["moirai"]) for item in json.loads(raw)["data"]]
        self.assertEqual(strip(c_raw), strip(p_raw))
        self.assertEqual(request(stack.url, "/ready")[0], 503)
        self.assertEqual(request(stack.url, "/ready?model=nope")[0], 404)

    def test_plain_and_explicit_managed_turns(self):
        for managed in (False, True):
            with self.subTest(managed=managed):
                stack = Stack(self, "c")
                body = {"model": "fake", "messages": [{"role": "user", "content": "hello"}]}
                if managed:
                    body["moirai_session_id"] = "new"
                status, headers, reply = stack.chat(body)
                self.assertEqual(status, 200)
                self.assertEqual(reply["choices"][0]["message"]["content"], "echo: hello")
                self.assertEqual(bool(reply.get("moirai_session_id")), managed)
                self.assertEqual(bool(headers.get("X-Moirai-Session-Id")), False)

    def test_openai_turns_take_native_post_turn_compaction(self):
        """The interim opt-out is lifted: a managed C-proxy conversation that crosses the post-turn
        checkpoint is compacted, and the next turn is seeded from the summary."""
        temporary = tempfile.TemporaryDirectory(prefix="moirai-proxy-c-")
        self.addCleanup(temporary.cleanup)
        from tests.test_compaction_parity import CONVERTER, synthetic_tokenizer
        directory = Path(temporary.name)
        trail = directory / "trail"
        tokenizer = synthetic_tokenizer(directory)
        vocabulary = directory / "vocabulary.bin"
        subprocess.run([sys.executable, str(CONVERTER), "--input", str(tokenizer), "--output",
                        str(vocabulary), "--control-tokens-output", str(directory / "tokens.c")],
                       check=True, stdout=subprocess.DEVNULL)
        compaction = {
            "tokenizer": str(tokenizer), "aot_vocabulary": str(vocabulary),
            "context_tokens": 1024, "reserve_tokens": 128, "recent_messages": 2,
            "post_turn_fraction": 0.5, "summary_in_session": True,
        }
        stack = Stack(self, "c", {
            "FAKE_MOIRAE_TRAIL": str(trail),
            "FAKE_MOIRAE_TRACK_USAGE": "1",
            "FAKE_MOIRAE_CONTEXT_LIMIT": "1024",
            "FAKE_MOIRAE_SHORT_REPLY": "1",
        }, compaction=compaction, compaction_template="qwen3.8-27b")
        session = "new"
        for text in ("alpha " * 40, "beta " * 40, "gamma " * 40):
            status, _, reply = stack.chat({
                "model": "granite", "moirai_session_id": session,
                "messages": [{"role": "user", "content": text}],
            })
            self.assertEqual(status, 200)
            session = reply["moirai_session_id"]
        prompts = trail.read_text().split("\n--\n")[:-1]
        self.assertTrue(any(
            "Summarize this whole conversation so far" in prompt for prompt in prompts), prompts)
        self.assertTrue(any(
            "Earlier conversation summary" in prompt and "gamma " * 39 in prompt
            for prompt in prompts), prompts)

    def test_managed_turn_can_continue_by_id(self):
        stack = Stack(self, "c")
        first = stack.chat({"model": "fake", "moirai_session_id": "new",
                            "messages": [{"role": "user", "content": "one"}]})[2]
        session = first["moirai_session_id"]
        second = stack.chat({"model": "fake", "moirai_session_id": session,
                             "messages": [{"role": "user", "content": "two"}]})[2]
        self.assertEqual(second["moirai_session_id"].lower(), session.lower())
        self.assertEqual(second["choices"][0]["message"]["content"], "echo: two")

    def test_streams_reasoning_and_tool_calls(self):
        stack = Stack(self, "c", {
            "FAKE_MOIRAE_QWEN_CALLS": json.dumps([
                "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>",
                "<function=read_file>\n<parameter=path>\nCHANGELOG.md\n</parameter>\n</function>"
            ])
        })
        status, _, chunks = stack.chat({
            "model": "qwen", "moirai_session_id": "new", "stream": True,
            "messages": [{"role": "user", "content": "read it"}],
            "tools": [{"type": "function", "function": {
                "name": "read_file", "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }}]
        })
        self.assertEqual(status, 200)
        text = "".join(choice["delta"].get("content", "") for chunk in chunks
                       for choice in chunk.get("choices", []))
        self.assertTrue(text.startswith("Plan it."), text)
        self.assertIn("</think>", text)
        calls = [call for chunk in chunks for choice in chunk.get("choices", [])
                 for call in choice["delta"].get("tool_calls", [])]
        self.assertEqual([call["index"] for call in calls], [0, 1])
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "README.md"})

    def test_bad_bodies_and_native_errors_are_openai_errors(self):
        stack = Stack(self)
        for body in ({}, {"messages": []}, {"messages": "hello"},
                     {"messages": [{"role": "user", "content": 7}]}):
            with self.subTest(body=body):
                self.assertEqual(stack.chat(body)[0], 400)
        too_long = {"model": "fake", "moirai_session_id": "new",
                    "messages": [{"role": "user", "content": "hello"}],
                    "chat_template_kwargs": []}
        self.assertEqual(stack.chat(too_long)[0], 400)
        self.assertEqual(request(stack.url, "/v1/not-there", {})[0], 404)

    def test_bearer_token_and_allowed_origin_with_body(self):
        stack = Stack(self, process_env={"MOIRAI_TEST_TOKEN": "secret"}, args=(
            "--auth-token-env", "MOIRAI_TEST_TOKEN", "--allowed-origin", "https://client.example"))
        self.assertEqual(request(stack.url, "/health")[0], 401)
        allowed = {"Origin": "https://client.example", "Authorization": "Bearer secret"}
        body = {"model": "fake", "messages": [{"role": "user", "content": "hello"}]}
        status, headers, _ = request(stack.url, "/v1/chat/completions", body, allowed)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Access-Control-Allow-Origin"], "https://client.example")
        denied = dict(allowed, Origin="https://denied.example")
        self.assertEqual(request(stack.url, "/health", headers=denied)[0], 403)
        wrong = dict(allowed, Authorization="Bearer wrong")
        self.assertEqual(request(stack.url, "/health", headers=wrong)[0], 403)

    def test_content_length_may_be_the_first_header(self):
        stack = Stack(self)
        body = json.dumps({"model": "fake", "messages": [
            {"role": "user", "content": "first header"}]}).encode()
        with socket.create_connection(("127.0.0.1", stack.port), timeout=5) as peer:
            peer.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + b"Content-Length: %d\r\n" % len(body)
                + b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n\r\n"
                + body)
            response = peer.recv(65536)
        self.assertIn(b"HTTP/1.1 200 OK", response)
        self.assertIn(b"echo: first header", response)

    def test_fragmented_large_body_is_accepted(self):
        stack = Stack(self)
        body = json.dumps({"model": "fake", "messages": [
            {"role": "user", "content": "large upload"}],
            "padding": "x" * 600000}).encode()
        headers = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            + b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
            + b"Content-Length: %d\r\n\r\n" % len(body)
        )
        with socket.create_connection(("127.0.0.1", stack.port), timeout=5) as peer:
            peer.sendall(headers)
            time.sleep(.1)
            for offset in range(0, len(body), 997):
                peer.sendall(body[offset:offset + 997])
            response = receive_all(peer)
        self.assertIn(b"HTTP/1.1 200 OK", response)
        reply = json.loads(response.split(b"\r\n\r\n", 1)[1])
        content = reply["choices"][0]["message"]["content"]
        self.assertEqual(content, "echo: large upload")

    def test_expect_continue_is_answered_before_the_body(self):
        stack = Stack(self)
        body = json.dumps({"model": "fake", "messages": [
            {"role": "user", "content": "continue"}]}).encode()
        with socket.create_connection(("127.0.0.1", stack.port), timeout=7) as peer:
            peer.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + b"Content-Length: %d\r\nExpect: 100-continue\r\n\r\n" % len(body))
            provisional = peer.recv(65536)
            self.assertTrue(provisional.startswith(b"HTTP/1.1 100 Continue\r\n"), provisional)
            peer.sendall(body)
            response = receive_all(peer)
        self.assertIn(b"HTTP/1.1 200 OK", response)
        self.assertIn(b"echo: continue", response)

    def test_incomplete_body_logs_only_transfer_diagnostics(self):
        stack = Stack(self)
        body = json.dumps({"model": "fake", "messages": [
            {"role": "user", "content": "secret request body"}]}).encode()
        declared = len(body)
        received = declared // 2
        with socket.create_connection(("127.0.0.1", stack.port), timeout=5) as peer:
            peer.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + b"Content-Length: %d\r\n\r\n" % declared
                + body[:received])
            peer.shutdown(socket.SHUT_WR)
            response = receive_all(peer)
        self.assertIn(b"HTTP/1.1 400 Bad Request", response)
        stack.process.terminate()
        stack.process.wait(timeout=10)
        diagnostics = stack.process.stderr.read().decode()
        self.assertIn(
            "incomplete request body: expected=%d received=%d reason=eof" %
            (declared, received), diagnostics)
        self.assertNotIn("secret request body", diagnostics)

    def test_stalled_body_is_reported_as_a_timeout(self):
        stack = Stack(self)
        body = json.dumps({"model": "fake", "messages": [
            {"role": "user", "content": "slow request body"}]}).encode()
        with socket.create_connection(("127.0.0.1", stack.port), timeout=8) as peer:
            peer.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + b"Content-Length: %d\r\n\r\n" % len(body)
                + body[:len(body) // 2])
            response = receive_all(peer)
        self.assertIn(b"HTTP/1.1 408 Request Timeout", response)
        self.assertIn(b"request body upload timed out", response)
        stack.process.terminate()
        stack.process.wait(timeout=10)
        diagnostics = stack.process.stderr.read().decode()
        self.assertIn(
            "incomplete request body: expected=%d received=%d reason=timeout" %
            (len(body), len(body) // 2), diagnostics)
        self.assertNotIn("slow request body", diagnostics)

    def test_a_client_may_disconnect_before_sending_headers(self):
        stack = Stack(self)
        with socket.create_connection(("127.0.0.1", stack.port), timeout=5):
            pass
        time.sleep(.1)
        self.assertEqual(request(stack.url, "/health")[0], 200)

    def test_shutdown_does_not_wait_for_an_idle_http_connection(self):
        stack = Stack(self)
        idle = socket.create_connection(("127.0.0.1", stack.port), timeout=5)
        self.addCleanup(idle.close)
        began = time.monotonic()
        stack.process.terminate()
        stack.process.wait(timeout=8)
        self.assertLess(time.monotonic() - began, 8)

    def test_proxy_uses_a_spawned_client_and_file_backed_state(self):
        stack = Stack(self)
        shared = Path(stack.fixture.socket + ".proxy-ipc")
        self.assertTrue(shared.is_file())
        self.assertEqual(shared.stat().st_mode & 0o777, 0o600)
        idle = socket.create_connection(("127.0.0.1", stack.port), timeout=5)
        self.addCleanup(idle.close)
        idle.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                     b"Content-Length: 1000\r\n\r\n{")
        deadline = time.monotonic() + 5
        children = ""
        while time.monotonic() < deadline:
            snapshot = subprocess.run(
                ["ps", "-axo", "pid=,ppid=,command="],
                capture_output=True, text=True, check=True).stdout
            children = "\n".join(
                line for line in snapshot.splitlines()
                if len(line.split(None, 2)) == 3 and
                line.split(None, 2)[1] == str(stack.process.pid))
            if "er-proxy-client" in children:
                break
            time.sleep(.05)
        self.assertIn("er-proxy-client", children)
        idle.close()
        stack.close()
        self.assertFalse(shared.exists())


class InstalledCProxyTests(unittest.TestCase):
    def test_install_proxy_installs_the_c_binary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "prefix"
            subprocess.run(["make", "install-proxy", "PREFIX=%s" % prefix],
                           cwd=ROOT, check=True, capture_output=True)
            program = prefix / "bin" / "moirai-proxy"
            self.assertTrue(program.is_file())
            self.assertTrue(os.access(program, os.X_OK))
            done = subprocess.run([str(program), "--help"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0)
            self.assertFalse((prefix / "lib" / "moirai-proxy" / "moirai_proxy_main.py").exists())


if __name__ == "__main__":
    unittest.main()
