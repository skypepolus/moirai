"""The OpenAI proxy (moirai/proxy.py) in front of the Python gateway's native socket, with the fake engine.

Most checks compare the proxy's answer with the gateway's own OpenAI endpoint for the same request: the proxy is meant to be
a drop-in for it."""
from pathlib import Path
import http.client
import json
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from moirai.proxy import Gateway, native_turn
from tests.test_parity import SCENARIOS, GatewayFixture, ROOT, _data_url, _png

CALL = "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Via:
    """A fixture's `run` against another URL."""

    def __init__(self, url):
        self.url = url

    run = GatewayFixture.run


def http_call(url, path, body=None, headers=None, method=None):
    request = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(),
                                     dict({"Content-Type": "application/json"}, **(headers or {})), method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        try:
            return error.code, dict(error.headers), error.read()
        finally:
            error.close()


class Stack:
    """A gateway with a native socket and a proxy on it."""

    def __init__(self, test, env=None, proxy_args=(), proxy_env=None, **options):
        # Most tests run the proxy unmanaged, one plain turn per request (its own default is managed)
        proxy_args = tuple(proxy_args) or ("--stateless", os.environ.get("TEST_PROXY_STATELESS", "unmanaged"))
        self.fixture = GatewayFixture(os.environ.get("TEST_PROXY_GATEWAY", "python"), env or {}, native=True, **options)
        test.addCleanup(self.fixture.close)
        self.proxy = self.start(self.fixture.socket, proxy_args, proxy_env)
        test.addCleanup(self.stop)
        self.url = self.proxy_url
        self.via = Via(self.url)

    def start(self, socket_path, args=(), env=None):
        port = free_port()
        self.proxy_url = "http://127.0.0.1:%d" % port
        program = ([str(ROOT / "build" / "moirai-proxy")] if
                   os.environ.get("TEST_PROXY_PROGRAM") == "c" else
                   [sys.executable, "-m", "moirai.proxy"])
        process = subprocess.Popen([*program, "--socket", socket_path, "--port", str(port), *args],
                                   cwd=ROOT, env=dict(os.environ, **(env or {})),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for _ in range(100):
            if process.poll() is not None:
                raise AssertionError("the proxy exited: " + process.stderr.read().decode())
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                return process
            except OSError:
                time.sleep(0.05)
        process.terminate()
        raise AssertionError("the proxy did not start")

    def stop(self):
        self.proxy.terminate()
        self.proxy.wait(timeout=30)
        self.proxy.stderr.close()


class ProxyTests(unittest.TestCase):
    def same(self, stack, payload, **checks):
        return stack.via.run(payload)

    def test_the_proxy_answers_as_the_gateway_does(self):
        stack = Stack(self)
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario["name"]):
                result = self.same(stack, scenario["payload"])
                self.assertEqual(result["status"], 200)
        self.same(stack, {"messages": [{"role": "system", "content": "Be brief."},
                                       {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                                       {"role": "user", "content": "again"}]})
        developer = stack.via.run({"messages": [{"role": "developer", "content": "Be brief."},
                                               {"role": "user", "content": "hi"}]})
        self.assertEqual(developer["status"], 200, "the developer role is a system message to the gateway")

    def test_replay_progress_keeps_its_kind_in_stream_comments(self):
        for gateway in ("python", "c"):
            for program in ("python", "c"):
                with self.subTest(
                        gateway=gateway, program=program), mock.patch.dict(
                        os.environ, {
                            "TEST_PROXY_GATEWAY": gateway,
                            "TEST_PROXY_PROGRAM": program,
                        }):
                    stack = Stack(
                        self, {"FAKE_MOIRAE_REPLAY_PROGRESS": "1"})
                    status, _, raw = http_call(
                        stack.url, "/v1/chat/completions",
                        {"model": "fake", "stream": True,
                         "messages": [{"role": "user", "content": "hello"}]})
                    self.assertEqual(status, 200)
                    comments = [
                        json.loads(match)
                        for match in re.findall(
                            rb": moirai-progress ([^\r\n]+)", raw)]
                    self.assertIn(
                        {"kind": "replay", "phase": "replaying",
                         "current": 2048, "total": 8192},
                        comments)

    def test_pictures_reach_the_gateway_as_the_gateway_would_read_them(self):
        stack = Stack(self)
        url = _data_url(_png(64, 48, (10, 200, 30)))
        for content in ([{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}],
                        [{"type": "image_url", "image_url": url}]):
            with self.subTest(content=content):
                self.assertEqual(self.same(stack, {"model": "qwen", "messages": [{"role": "user", "content": content}]})["status"],
                                 200)
                self.assertEqual(self.same(stack, {"model": "fake", "messages": [{"role": "user", "content": content}]})["status"],
                                 400, "a model without vision")
        bad = stack.via.run({"model": "qwen", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})
        self.assertEqual(bad["status"], 400)

    def test_models_health_and_readiness(self):
        stack = Stack(self)
        _, _, via = http_call(stack.url, "/v1/models")
        native = stack.fixture.native("models")
        self.assertEqual(sorted(m["id"] for m in json.loads(via)["data"]),
                         sorted(m["id"] for m in native["models"]))
        self.assertEqual(json.loads(http_call(stack.url, "/health")[2]), {"status": "ok"})
        status, _, body = http_call(stack.url, "/ready")
        self.assertEqual((status, json.loads(body)["status"]), (503, "not_loaded"))
        self.assertEqual(http_call(stack.url, "/ready?model=nope")[0], 404)
        self.assertEqual(http_call(stack.url, "/v1/moirai/conversations")[0], 404, "the gateway's other endpoints stay off")
        self.assertEqual(http_call(stack.url, "/v1/moirai/events")[0], 404)

    def test_a_bad_request_is_a_400_as_on_the_gateway(self):
        stack = Stack(self)
        user = {"role": "user", "content": "hi"}
        for payload in ({"messages": []}, {"messages": "hi"}, {"messages": [{"role": "robot", "content": "x"}]},
                        {"messages": [user, {"role": "assistant", "content": "x"}]},
                        {"messages": [{"role": "user", "content": 7}]},
                        {"messages": [{"role": "user", "content": [{"type": "audio"}]}]},
                        {"messages": [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}, user]},
                        {"messages": [user], "tools": "x"}, {"messages": [user], "tools": [{"type": "retrieval"}]},
                        {"messages": [user], "tool_choice": "maybe"},
                        {"messages": [{"role": "tool", "content": "x"}]},
                        {"messages": [user], "model": 7},
                        {"messages": [user], "moirai_session_id": "nope"}):
            with self.subTest(payload=payload):
                via = stack.via.run(payload)    # (a gateway's own endpoint may be laxer than the proxy: tool_choice, for one)
                self.assertEqual((via["status"], via["body"]["error"]["type"]), (400, "moirai_error"))
        self.assertEqual(stack.via.run({"messages": [user], "model": "nope"})["status"], 404)
        self.assertEqual(stack.via.run({"messages": [user], "chat_template_kwargs": []})["status"], 400,
                         "stricter than the gateway, which looks at it only for a model that has a thinking mode")
        self.assertEqual(http_call(stack.url, "/v1/chat/completions", method="POST")[0], 400, "no body")
        raw = urllib.request.Request(stack.url + "/v1/chat/completions", b"not json", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(raw, timeout=30)
        self.assertEqual(caught.exception.code, 400)
        self.assertEqual(http_call(stack.url, "/v1/other", {})[0], 404)

    def test_slash_commands_are_rejected_before_forwarding(self):
        stack = Stack(self)
        for content, stream in (("/unknown command", False),
                                ([{"type": "text", "text": "/multi"},
                                  {"type": "text", "text": " command"}], True),
                                ("//not an escape in the proxy", False)):
            with self.subTest(content=content, stream=stream):
                result = stack.via.run({"model": "no-such-model", "stream": stream,
                                        "messages": [{"role": "user", "content": content}]})
                self.assertEqual(result["status"], 400)
                error = result["body"]["error"]
                self.assertEqual((error["type"], error["param"], error["code"]),
                                 ("invalid_request_error", "messages", "unknown_command"))
                self.assertIn("unknown command", error["message"])
        self.assertEqual(stack.fixture.state(), [], "the rejected turns never reached an engine")

        history = stack.via.run({"model": "fake", "messages": [
            {"role": "user", "content": "/old input"}, {"role": "assistant", "content": "old reply"},
            {"role": "user", "content": "a normal input"}]})
        self.assertEqual(history["status"], 200, "only the newest effective user input is checked")
        non_printable = stack.via.run({"model": "fake", "messages": [
            {"role": "user", "content": "/one\nline"}]})
        self.assertEqual(non_printable["status"], 200, "the slash form is only printable command-shaped text")

        call = {"id": "call_1", "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\": \"README.md\"}"}}
        tool_stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        tools = tool_stack.via.run({"model": "qwen", "tools": TOOLS, "messages": [
            {"role": "user", "content": "read it"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "/tool output"}]})
        self.assertEqual(tools["status"], 200, "a trailing tool result is not a user command")

    def test_a_reply_that_ends_badly_is_reported_as_on_the_gateway(self):
        payload = {"messages": [{"role": "user", "content": "a prompt that is long"}]}
        stack = Stack(self, {"FAKE_MOIRAE_REPLY_ETB": "1"})
        for stream in (False, True):
            self.same(stack, dict(payload, stream=stream))
        stack = Stack(self, {"FAKE_MOIRAE_REPLY_FAIL": "1"})
        self.same(stack, payload)
        failed = stack.via.run(dict(payload, stream=True))["body"]
        self.assertEqual([c["error"]["message"] for c in failed if "error" in c], ["the backend failed while generating"])
        self.assertEqual(failed[-1], {"done": True})
        stack = Stack(self, {"FAKE_MOIRAE_MAX_PROMPT": "3"})
        for stream in (False, True):    # a streamed one is a proper 400 too: the proxy has not sent a status yet
            result = stack.via.run(dict(payload, stream=stream))
            self.assertEqual((result["status"], result["body"]["error"]["code"]), (400, "context_length_exceeded"))

    def test_reasoning_and_the_clients_tools_are_translated_both_ways(self):
        stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        payload = {"model": "qwen", "tools": TOOLS, "messages": [{"role": "user", "content": "read it"}]}
        self.assertEqual(self.same(stack, payload)["status"], 200)
        reply = stack.via.run(payload)["body"]["choices"][0]
        self.assertEqual(reply["finish_reason"], "tool_calls")
        call = reply["message"]["tool_calls"][0]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])),
                         ("read_file", {"path": "README.md"}))
        self.assertTrue(reply["message"]["content"].startswith("Plan it.\n</think>\n\nChecking."), reply["message"])
        follow = {"model": "qwen", "tools": TOOLS, "messages": [
            {"role": "user", "content": "read it"}, {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": "# README"}]}
        for stream in (False, True):
            self.assertEqual(stack.via.run(dict(follow, stream=stream))["status"], 200)
        self.assertEqual(stack.via.run(dict(follow, tool_choice="none", tools=TOOLS))["status"], 200)
        self.assertEqual(stack.via.run(dict(payload, tools=[{"type": "function", "function": {"name": "x"}}], model="fake"))
                         ["status"], 400, "client tools for a model without them")

    def test_client_tool_loops_default_to_low_reasoning(self):
        base = {"model": "qwen", "tools": TOOLS, "messages": [{"role": "user", "content": "read it"}]}
        request, _ = native_turn(base)
        self.assertEqual(request["effort"], "low")
        self.assertNotIn("compaction", request)
        for extra in ({"reasoning_effort": "xhigh"}, {"chat_template_kwargs": {"reasoning_effort": "medium"}}):
            with self.subTest(extra=extra):
                request, _ = native_turn(dict(base, **extra))
                expected = extra.get("reasoning_effort") or extra["chat_template_kwargs"]["reasoning_effort"]
                self.assertEqual(request["effort"], expected)
        request, _ = native_turn(dict(base, enable_thinking=False))
        self.assertFalse(request["thinking"])
        self.assertNotIn("effort", request)
        request, _ = native_turn(dict(base, tool_choice="none"))
        self.assertNotIn("effort", request)
        request, _ = native_turn({"model": "qwen", "messages": base["messages"]})
        self.assertNotIn("effort", request)

    def test_reasoning_can_be_a_field_of_its_own(self):
        stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])}, proxy_args=("--reasoning", "field"))
        payload = {"model": "qwen", "tools": TOOLS, "messages": [{"role": "user", "content": "read it"}]}
        message = stack.via.run(payload)["body"]["choices"][0]["message"]
        self.assertEqual((message["reasoning_content"], message["content"]), ("Plan it.\n", "Checking.\n\n"))
        deltas = [c["choices"][0]["delta"] for c in stack.via.run(dict(payload, stream=True))["body"] if c.get("choices")]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "Plan it.\n")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Checking.\n\n")
        self.assertEqual(sum("tool_calls" in d for d in deltas), 1)

    def test_invalid_client_tool_output_is_non_retryable(self):
        stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL] * 9)})
        payload = {
            "model": "qwen", "tools": TOOLS,
            "messages": [{"role": "user", "content": "read it"}]}
        result = stack.via.run(payload)
        self.assertEqual(result["status"], 422)
        self.assertEqual(result["body"]["error"]["code"], "invalid_tool_output")
        stream_stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL] * 9)})
        streamed = stream_stack.via.run(dict(payload, stream=True, moirai_session_id="new"))
        if streamed["status"] == 200:
            errors = [chunk["error"] for chunk in streamed["body"]
                      if isinstance(chunk, dict) and "error" in chunk]
            self.assertEqual(errors[0]["code"], "invalid_tool_output")
        else:
            self.assertEqual(streamed["status"], 422)
            self.assertEqual(streamed["body"]["error"]["code"], "invalid_tool_output")

    def test_a_managed_conversation_goes_through_the_proxy(self):
        stack = Stack(self)
        first = stack.via.run({"moirai_session_id": "new", "messages": [{"role": "user", "content": "hello"}]})
        session = first["body"]["moirai_session_id"]
        self.assertRegex(session, "^[0-9A-F]{16}$")
        streamed = http.client.HTTPConnection("127.0.0.1", int(stack.url.rsplit(":", 1)[1]), timeout=30)
        streamed.request("POST", "/v1/chat/completions", json.dumps({
            "model": "fake", "stream": True, "moirai_session_id": session,
            "messages": [{"role": "user", "content": "again"}]}), {"Content-Type": "application/json"})
        response = streamed.getresponse()
        self.assertEqual((response.status, response.getheader("X-Moirai-Session-Id")), (200, session))
        text = "".join(json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                       for line in response.read().decode().splitlines()
                       if line.startswith("data: {"))
        self.assertEqual(text, "echo: again")
        streamed.close()
        for payload in ({"moirai_session_id": session, "model": "fake", "messages": [
                            {"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
                        {"moirai_session_id": "new", "model": "fake", "messages": [
                            {"role": "tool", "tool_call_id": "c", "content": "x"}]}):
            with self.subTest(payload=payload):
                self.assertEqual(stack.via.run(payload)["status"], 400)
        status, _, _ = http_call(stack.url, "/v1/chat/completions", {
            "moirai_session_id": session, "messages": [{"role": "user", "content": "no model"}]})
        self.assertEqual(status, 400, "a managed turn names its model")
        busy = stack.via.run({"moirai_session_id": "new", "model": "fake", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(busy["status"], 409, "another conversation is open in the gateway: release it first")

    @unittest.skipIf(os.environ.get("TEST_PROXY_STATELESS") == "managed", "a managed request waits instead: StatelessTests")
    def test_a_busy_gateway_gets_a_retry_after(self):
        stack = Stack(self, {"FAKE_MOIRAE_HOLD_REPLY": "1"})
        sessions = stack.fixture.root / "sessions"
        holder = threading.Thread(target=lambda: stack.via.run({"messages": [{"role": "user", "content": "first"}]}),
                                  daemon=True)
        holder.start()
        deadline = time.monotonic() + 15
        while not any((directory / "waiting").exists() for directory in sessions.iterdir() if directory.is_dir()):
            self.assertLess(time.monotonic(), deadline, "the engine did not start")
            time.sleep(0.05)
        status, headers, body = http_call(stack.url, "/v1/chat/completions",
                                          {"model": "fake", "messages": [{"role": "user", "content": "second"}]})
        self.assertEqual((status, headers.get("Retry-After"), body), (429, "1", b""))
        for directory in sessions.iterdir():
            (directory / "release").touch()
        holder.join(30)

    def test_a_token_and_origins_guard_the_proxy(self):
        stack = Stack(self, proxy_args=("--auth-token-env", "PROXY_TOKEN", "--allowed-origin", "http://app.example"),
                      proxy_env={"PROXY_TOKEN": "s3cret"})
        body = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(http_call(stack.url, "/v1/chat/completions", body)[0], 401)
        self.assertEqual(http_call(stack.url, "/v1/models", headers={"Authorization": "Bearer nope"})[0], 403)
        good = {"Authorization": "Bearer s3cret"}
        self.assertEqual(http_call(stack.url, "/v1/chat/completions", body, good)[0], 200)
        status, headers, _ = http_call(stack.url, "/v1/models", headers=dict(good, Origin="http://app.example"))
        self.assertEqual((status, headers["Access-Control-Allow-Origin"]), (200, "http://app.example"))
        self.assertEqual(http_call(stack.url, "/v1/models", headers=dict(good, Origin="http://evil.example"))[0], 403)
        status, headers, _ = http_call(stack.url, "/v1/chat/completions", headers=good, method="OPTIONS")
        self.assertEqual(status, 204)
        refused = subprocess.run([sys.executable, "-m", "moirai.proxy", "--host", "0.0.0.0", "--port", "1"], cwd=ROOT,
                                 capture_output=True, timeout=30)
        self.assertEqual(refused.returncode, 2, "an exposed proxy needs a token and origins")
        self.assertIn(b"non-loopback", refused.stderr)

    def test_without_a_gateway_the_proxy_says_so(self):
        stack = Stack(self)
        lonely = stack.start(os.path.join(stack.fixture.socket_directory, "nobody"))
        self.addCleanup(lambda: (lonely.terminate(), lonely.wait(timeout=30), lonely.stderr.close()))
        url = stack.proxy_url
        status, _, raw = http_call(url, "/v1/chat/completions", {
            "model": "fake", "messages": [{"role": "user", "content": "/no gateway needed"}]})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (400, "unknown_command"))
        for path, body in (("/health", None), ("/v1/models", None), ("/v1/chat/completions",
                                                                     {"messages": [{"role": "user", "content": "hi"}]})):
            with self.subTest(path=path):
                self.assertEqual(http_call(url, path, body)[0], 503)


class StatelessTests(unittest.TestCase):
    """`--stateless managed`: a client that replays its transcript is served from managed conversations."""

    def stack(self, env=None):
        stack = Stack(self, env, proxy_args=("--stateless", "managed"))
        stack.gateway = Gateway(stack.fixture.socket)
        return stack

    @staticmethod
    def ask(stack, messages, stream=False, **extra):
        """(the assistant message, the conversation the proxy used or None)."""
        body = dict({"model": "qwen", "messages": messages, "stream": stream}, **extra)
        if not stream:
            status, headers, raw = http_call(stack.url, "/v1/chat/completions", body)
            assert status == 200, raw
            return json.loads(raw)["choices"][0]["message"], headers.get("X-Moirai-Session-Id")
        connection = http.client.HTTPConnection("127.0.0.1", int(stack.url.rsplit(":", 1)[1]), timeout=30)
        connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 200, response.read()
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in response.read().decode().splitlines()
                  if line.startswith("data: {")]
        connection.close()
        return ({"role": "assistant", "content": "".join(d.get("content", "") for d in deltas)},
                response.getheader("X-Moirai-Session-Id"))

    @staticmethod
    def conversations(stack):
        listing = stack.gateway.unary({"op": "conversation.list"})
        return {item["id"]: item["messages"] for item in listing["conversations"]}

    def test_it_is_what_a_proxy_does_without_the_option(self):
        stack = self.stack()
        plain = stack.start(stack.fixture.socket)    # no --stateless
        self.addCleanup(lambda: (plain.terminate(), plain.wait(timeout=30), plain.stderr.close()))
        stack.url = stack.proxy_url
        _, session = self.ask(stack, [{"role": "user", "content": "hello"}])
        self.assertRegex(session, "^[0-9A-F]{16}$")

    def test_a_transcript_continues_its_conversation(self):
        stack = self.stack()
        transcript = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "one"}]
        reply, session = self.ask(stack, transcript)
        self.assertRegex(session, "^[0-9A-F]{16}$")
        for index, (stream, text) in enumerate(((False, "two"), (True, "three"), (False, "four"))):
            transcript += [reply, {"role": "user", "content": text}]
            reply, again = self.ask(stack, transcript, stream)
            self.assertEqual(again, session, "step %d" % index)
        counts = self.conversations(stack)
        self.assertEqual(list(counts), [session], "one conversation, not one per request")
        self.assertEqual(counts[session], 9, "the system message, then each request added its tail and the reply, and no earlier message again")

    def test_a_client_can_truncate_the_prefix_and_keep_the_native_conversation(self):
        stack = self.stack()
        transcript = [{"role": "user", "content": "one"}]
        first, session = self.ask(stack, transcript)
        second, again = self.ask(stack, transcript + [first, {"role": "user", "content": "two"}])
        self.assertEqual(again, session)

        retained = [{"role": "user", "content": "two"}, second,
                    {"role": "user", "content": "three"}]
        third, continued = self.ask(stack, retained)
        self.assertEqual(continued, session,
                         "a retained suffix of the user turns identifies the existing conversation")
        exact = self.ask(stack, retained + [third, {"role": "user", "content": "four"}])[1]
        self.assertEqual(exact, session)
        self.assertEqual(self.conversations(stack)[session], 8,
                         "the truncated assistant/user prefix was not replayed into the native conversation")
        directory = Path(stack.fixture.socket_directory) / "proxy-mapping.json.users"
        records = list(directory.glob("*.json"))
        self.assertTrue(records)
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        for record in records:
            self.assertEqual(stat.S_IMODE(record.stat().st_mode), 0o600)
            state = record.read_text()
            self.assertNotIn('"one"', state, "the file keeps fingerprints, not user text")
            self.assertNotIn('"two"', state)
            self.assertEqual(len(json.loads(state)["users"]), 4,
                             "exact hits preserve the older user suffix stored by the proxy")

    def test_truncated_user_state_survives_a_proxy_restart(self):
        stack = self.stack()
        transcript = [{"role": "user", "content": "one"}]
        first, session = self.ask(stack, transcript)
        transcript += [first, {"role": "user", "content": "two"}]
        reply, again = self.ask(stack, transcript)
        self.assertEqual(again, session)
        self.restart(stack)

        retained = [{"role": "user", "content": "two"}, reply,
                    {"role": "user", "content": "three"}]
        _, continued = self.ask(stack, retained)
        self.assertEqual(continued, session)

    def test_a_damaged_user_sidecar_falls_back_to_replay(self):
        stack = self.stack()
        first, session = self.ask(stack, [{"role": "user", "content": "one"}])
        second, again = self.ask(stack, [
            {"role": "user", "content": "one"}, first,
            {"role": "user", "content": "two"},
        ])
        self.assertEqual(again, session)
        directory = Path(stack.fixture.socket_directory) / "proxy-mapping.json.users"
        record = next(directory.glob("*.json"))
        record.write_text("{damaged")

        _, replayed = self.ask(stack, [
            {"role": "user", "content": "two"}, second,
            {"role": "user", "content": "three"},
        ])
        self.assertNotIn(replayed, (None, session))
        valid = []
        for candidate in directory.glob("*.json"):
            try:
                valid.append(json.loads(candidate.read_text()))
            except ValueError:
                pass
        self.assertTrue(any(entry["conversation"] != session for entry in valid),
                        "the normal replay created state for its new conversation")

    def test_a_truncated_user_suffix_must_identify_one_conversation(self):
        stack = self.stack()
        sessions = set()
        replies = {}
        for first in ("left", "right"):
            reply, session = self.ask(stack, [{"role": "user", "content": first}])
            reply, again = self.ask(stack, [
                {"role": "user", "content": first}, reply,
                {"role": "user", "content": "same"},
            ])
            self.assertEqual(again, session)
            sessions.add(session)
            replies[first] = reply
        self.assertEqual(len(sessions), 2)

        edited = dict(replies["left"], content="the client changed the assistant history")
        _, result = self.ask(stack, [
            {"role": "user", "content": "same"}, edited,
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn(result, sessions,
                         "two retained user chains are ambiguous, so the proxy replays into a new conversation")

    def test_state_off_does_not_enable_truncated_user_matching(self):
        stack = self.stack()
        self.restart(stack, "--stateless", "managed", "--state", "off")
        transcript = [{"role": "user", "content": "one"}]
        first, session = self.ask(stack, transcript)
        second, again = self.ask(stack, transcript + [first, {"role": "user", "content": "two"}])
        self.assertEqual(again, session)
        _, continued = self.ask(stack, [
            {"role": "user", "content": "two"}, second,
            {"role": "user", "content": "three"},
        ])
        self.assertNotEqual(continued, session)
        self.assertFalse((Path(stack.fixture.socket_directory) / "proxy-mapping.json.users").exists())

    def test_a_reply_sent_back_without_its_reasoning_still_continues(self):
        stack = self.stack()
        transcript = [{"role": "user", "content": "one"}]
        reply, session = self.ask(stack, transcript)
        stripped = {"role": "assistant", "content": reply["content"].rsplit("</think>", 1)[-1].strip() + "\n"}
        reply, again = self.ask(stack, transcript + [stripped, {"role": "user", "content": "two"}])
        self.assertEqual(again, session)

    def test_a_changed_transcript_starts_a_conversation_seeded_with_it(self):
        stack = self.stack()
        transcript = [{"role": "user", "content": "one"}]
        reply, first = self.ask(stack, transcript)
        edited = dict(reply, content="something else")
        again, second = self.ask(stack, transcript + [edited, {"role": "user", "content": "two"}])
        self.assertRegex(second, "^[0-9A-F]{16}$")
        self.assertNotEqual(first, second)
        regenerated, third = self.ask(stack, transcript)
        self.assertNotIn(third, (first, second), "a replayed request starts afresh: the conversation moved on")
        self.assertEqual(set(self.conversations(stack)), {first, second, third})

    def test_two_chats_take_turns(self):
        stack = self.stack()
        chats = {name: [{"role": "user", "content": name}] for name in "AB"}
        sessions = {}
        for name in "AB":
            reply, sessions[name] = self.ask(stack, chats[name])
            chats[name] += [reply]
        self.assertNotEqual(*sessions.values())
        for name in "ABA":
            chats[name].append({"role": "user", "content": name + "2"})
            reply, session = self.ask(stack, chats[name])
            self.assertEqual(session, sessions[name], name)
            chats[name] += [reply]

    def test_a_conversation_that_changed_meanwhile_is_not_appended_to(self):
        stack = self.stack()
        transcript = [{"role": "user", "content": "one"}]
        reply, session = self.ask(stack, transcript)
        stack.gateway.unary({"op": "conversation.release", "id": session})
        exchange = stack.gateway.turn({"model": "qwen", "conversation": session, "input": {"role": "user", "content": "other"}})
        while (frame := exchange.frame()) and frame.get("event") not in ("end", "error"):
            pass
        exchange.close()
        self.assertEqual(frame["event"], "end", frame)
        stack.gateway.unary({"op": "conversation.release", "id": session})
        again, second = self.ask(stack, transcript + [reply, {"role": "user", "content": "two"}])
        self.assertNotIn(second, (None, session), "expect_messages refused the append: a new conversation takes the transcript")

    def test_a_stale_user_suffix_is_refused_by_expect_messages(self):
        stack = self.stack()
        first, session = self.ask(stack, [{"role": "user", "content": "one"}])
        second, again = self.ask(stack, [
            {"role": "user", "content": "one"}, first,
            {"role": "user", "content": "two"},
        ])
        self.assertEqual(again, session)
        stack.gateway.unary({"op": "conversation.release", "id": session})
        exchange = stack.gateway.turn({
            "model": "qwen", "conversation": session,
            "input": {"role": "user", "content": "changed elsewhere"},
        })
        while (frame := exchange.frame()) and frame.get("event") not in ("end", "error"):
            pass
        exchange.close()
        self.assertEqual(frame["event"], "end", frame)
        stack.gateway.unary({"op": "conversation.release", "id": session})

        _, replayed = self.ask(stack, [
            {"role": "user", "content": "two"}, second,
            {"role": "user", "content": "three"},
        ])
        self.assertNotIn(replayed, (None, session),
                         "the suffix found the session, but the gateway refused its stale message count")

    def test_tool_results_continue_the_conversation_that_made_the_calls(self):
        stack = self.stack({"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        transcript = [{"role": "user", "content": "read it"}]
        reply, session = self.ask(stack, transcript, tools=TOOLS)
        self.assertEqual(len(reply["tool_calls"]), 1)
        transcript += [reply, {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": "# README"}]
        _, again = self.ask(stack, transcript, tools=TOOLS)
        self.assertEqual(again, session)

    def test_tool_results_of_an_unknown_conversation_run_unmanaged(self):
        stack = self.stack({"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"x\"}"}}
        messages = [{"role": "user", "content": "read it"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "# README"}]
        _, session = self.ask(stack, messages, tools=TOOLS)
        self.assertIsNone(session)

    def test_truncated_tool_history_does_not_use_user_suffix_matching(self):
        stack = self.stack({"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        transcript = [{"role": "user", "content": "read it"}]
        reply, session = self.ask(stack, transcript, tools=TOOLS)
        messages = [reply, {
            "role": "tool", "tool_call_id": reply["tool_calls"][0]["id"],
            "content": "# README",
        }]
        _, continued = self.ask(stack, messages, tools=TOOLS)
        self.assertIsNone(continued, "tool results need exact pending-call history, not a user suffix")
        self.assertIn(session, self.conversations(stack))

    def test_a_chat_waits_for_the_reply_of_another_chat(self):
        stack = self.stack({"FAKE_MOIRAE_HOLD_REPLY": "1"})
        sessions = stack.fixture.root / "sessions"
        first = threading.Thread(target=lambda: self.ask(stack, [{"role": "user", "content": "first"}]), daemon=True)
        first.start()
        deadline = time.monotonic() + 15
        while not any((directory / "waiting").exists() for directory in sessions.iterdir() if directory.is_dir()):
            self.assertLess(time.monotonic(), deadline, "the engine did not start")
            time.sleep(0.05)
        answered = []
        second = threading.Thread(target=lambda: answered.append(http_call(stack.url, "/v1/chat/completions", {
            "model": "qwen", "messages": [{"role": "user", "content": "second"}]})[0]), daemon=True)
        second.start()
        second.join(1.5)
        if os.environ.get("TEST_PROXY_GATEWAY", "python") == "python":
            self.assertEqual(answered, [429], "the Python gateway's own queue is full: it says so at once")
            for directory in sessions.iterdir():
                (directory / "release").touch()
            return
        self.assertEqual(answered, [], "the C gateway holds one conversation: the proxy waits, and does not refuse")
        deadline = time.monotonic() + 30
        while second.is_alive() and time.monotonic() < deadline:    # each engine holds its reply until released
            for directory in sessions.iterdir():
                if directory.is_dir():
                    (directory / "release").touch()
            second.join(0.2)
        first.join(30)
        self.assertEqual(answered, [200], "answered once the first reply was done")

    @staticmethod
    def restart(stack, *args):
        """The proxy stopped and started again on the same gateway, as a restart of the machine's service would."""
        stack.stop()
        stack.proxy = stack.start(stack.fixture.socket, args or ("--stateless", "managed"))
        stack.url = stack.proxy_url

    def test_a_restarted_proxy_goes_on_with_its_chats(self):
        stack = self.stack()
        state = os.path.join(stack.fixture.socket_directory, "proxy-mapping.json")
        chats = {name: [{"role": "user", "content": name}] for name in ("A", "B")}
        sessions = {}
        for name in chats:
            reply, sessions[name] = self.ask(stack, chats[name])
            chats[name].append(reply)
        self.assertEqual(stat.S_IMODE(os.stat(state).st_mode), 0o600)
        text = open(state).read()
        for secret in ("\"A\"", "echo: A"):
            self.assertNotIn(secret, text, "the file holds fingerprints, not what was said")
        self.restart(stack)
        for name in "AB":    # the proxy knew neither: it read them from its file
            chats[name].append({"role": "user", "content": name + "2"})
            reply, session = self.ask(stack, chats[name])
            self.assertEqual(session, sessions[name], name)
            chats[name].append(reply)
        counts = self.conversations(stack)
        self.assertEqual(sorted(counts), sorted(sessions.values()), "no conversation was started again")

    def test_a_restarted_proxy_releases_the_conversation_it_left_open(self):
        stack = self.stack()
        _, first = self.ask(stack, [{"role": "user", "content": "left open"}])
        self.restart(stack)
        reply, second = self.ask(stack, [{"role": "user", "content": "another chat"}])
        self.assertRegex(second, "^[0-9A-F]{16}$", "a second conversation was opened, so the first was released")
        self.assertNotEqual(first, second)

    def test_a_state_that_is_stale_or_damaged_costs_nothing_but_a_seed(self):
        stack = self.stack()
        state = os.path.join(stack.fixture.socket_directory, "proxy-mapping.json")
        chat = [{"role": "user", "content": "one"}]
        reply, first = self.ask(stack, chat)
        chat += [reply, {"role": "user", "content": "two"}]
        stack.stop()
        with open(state, "w") as damaged:
            damaged.write("{not json")
        stack.proxy = stack.start(stack.fixture.socket, ("--stateless", "managed"))
        stack.url = stack.proxy_url
        # Without its file the proxy does not know the conversation it left open (it might be another client's): that
        # one is released as its owner would.
        stack.gateway.unary({"op": "conversation.release", "id": first})
        reply, second = self.ask(stack, chat)
        self.assertRegex(second, "^[0-9A-F]{16}$")
        self.assertNotEqual(second, first, "nothing was known: the transcript seeded a conversation")
        self.assertEqual(json.load(open(state))["version"], 1, "and the file is whole again")

    def test_state_off_keeps_no_file(self):
        stack = self.stack()
        self.restart(stack, "--stateless", "managed", "--state", "off")
        transcript = [{"role": "user", "content": "nothing kept"}]
        reply, session = self.ask(stack, transcript)
        reply, again = self.ask(stack, transcript + [reply, {"role": "user", "content": "continue in memory"}])
        self.assertEqual(again, session, "disabling persistence must keep the process-local mapping")
        self.assertNotIn("proxy-mapping.json", os.listdir(stack.fixture.socket_directory))

    def test_what_the_gateway_cannot_seed_is_run_unmanaged(self):
        stack = self.stack()
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
        reply, session = self.ask(stack, messages, model="fake")
        self.assertIsNone(session)
        self.assertIn("Conversation transcript", reply["content"], "answered, as an unmanaged turn")

    def test_a_named_conversation_is_not_remapped(self):
        stack = self.stack()
        first = stack.via.run({"moirai_session_id": "new", "messages": [{"role": "user", "content": "hello"}]})
        self.assertRegex(first["body"]["moirai_session_id"], "^[0-9A-F]{16}$")


class InstalledProxyTests(unittest.TestCase):
    """`make install-proxy`: the moirai-proxy command, run from anywhere, through a symbolic link, in front of a gateway."""

    def test_the_installed_command_serves_from_any_directory(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            prefix, elsewhere = Path(temp) / "prefix", Path(temp) / "elsewhere"
            subprocess.run(["make", "install-proxy-python", "PREFIX=%s" % prefix],
                           cwd=ROOT, check=True, capture_output=True)
            (elsewhere / "moirai_proxy").mkdir(parents=True)    # a directory of the user's must not shadow the proxy
            (elsewhere / "moirai_proxy" / "proxy.py").write_text("raise SystemExit('the wrong proxy')")
            link = elsewhere / "mp"
            link.symlink_to(prefix / "bin" / "moirai-proxy")
            fixture = GatewayFixture("python", {}, native=True)
            self.addCleanup(fixture.close)
            port = free_port()
            process = subprocess.Popen([str(link), "--socket", fixture.socket, "--port", str(port)], cwd=elsewhere,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.addCleanup(lambda: (process.terminate(), process.wait(timeout=30), process.stderr.close()))
            url = "http://127.0.0.1:%d" % port
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    self.assertIsNone(process.poll(), process.stderr.read().decode() if process.poll() is not None else "")
                    time.sleep(0.05)
            status, _, body = http_call(url, "/v1/chat/completions", {"model": "fake", "messages": [
                {"role": "user", "content": "hello"}]})
            self.assertEqual(status, 200, body)
            self.assertIn("echo: hello", json.loads(body)["choices"][0]["message"]["content"])
            busy = subprocess.run([str(link), "--socket", fixture.socket, "--port", str(port)], cwd=elsewhere,
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(busy.returncode, 1)
            self.assertIn("cannot listen on 127.0.0.1:%d" % port, busy.stderr)
            self.assertIn("--port", busy.stderr, "it says what to do")
            process.terminate()
            process.wait(timeout=30)
            subprocess.run(["make", "uninstall", "PREFIX=%s" % prefix], cwd=ROOT, check=True, capture_output=True)
            self.assertFalse((prefix / "bin" / "moirai-proxy").exists())
            self.assertFalse((prefix / "lib" / "moirai-proxy").exists())

    def test_it_is_missing_with_a_message_when_not_installed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            lonely = Path(temp) / "bin"
            lonely.mkdir()
            (lonely / "moirai-proxy").write_text((ROOT / "moirai-proxy.sh").read_text())
            (lonely / "moirai-proxy").chmod(0o755)
            done = subprocess.run([str(lonely / "moirai-proxy")], capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 1)
            self.assertIn("its files are missing", done.stderr)


if __name__ == "__main__":
    unittest.main()
