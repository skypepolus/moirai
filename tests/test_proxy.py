"""The OpenAI proxy (moirai/proxy.py) in front of the Python gateway's native socket, with the fake engine.

Most checks compare the proxy's answer with the gateway's own OpenAI endpoint for the same request: the proxy is meant to be
a drop-in for it."""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

from tests.test_parity import SCENARIOS, GatewayFixture, ROOT, _data_url, _png

CALL = "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def anonymous(value):
    """The result with the random call ids made alike."""
    return json.loads(re.sub(r"call_[0-9a-zA-Z]+", "call_x", json.dumps(value)))


def digest(result):
    """A streamed answer as its content, its calls and its finish reason: how it is cut into chunks is not the point."""
    if not isinstance(result["body"], list):
        return anonymous(result)
    deltas = [(c["choices"][0]["delta"], c["choices"][0]["finish_reason"]) for c in result["body"] if c.get("choices")]
    return anonymous({"status": result["status"],
                      "content": "".join(d.get("content", "") for d, _ in deltas),
                      "calls": [d["tool_calls"] for d, _ in deltas if "tool_calls" in d],
                      "finish": [f for _, f in deltas if f]})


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
        self.fixture = GatewayFixture(os.environ.get("TEST_PROXY_GATEWAY", "python"), env or {}, native=True, **options)
        test.addCleanup(self.fixture.close)
        self.proxy = self.start(self.fixture.socket, proxy_args, proxy_env)
        test.addCleanup(self.stop)
        self.url = self.proxy_url
        self.direct = Via(self.fixture.url)
        self.via = Via(self.url)

    def start(self, socket_path, args=(), env=None):
        port = free_port()
        self.proxy_url = "http://127.0.0.1:%d" % port
        process = subprocess.Popen([sys.executable, "-m", "moirai.proxy", "--socket", socket_path, "--port", str(port),
                                    *args], cwd=ROOT, env=dict(os.environ, **(env or {})),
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
        """The gateway's answer and the proxy's, which must be alike."""
        direct, via = stack.direct.run(payload), stack.via.run(payload)
        self.assertEqual(anonymous(via), anonymous(direct))
        return via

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
        _, _, direct = http_call(stack.fixture.url, "/v1/models")
        strip = lambda raw: [dict(m, created=0) for m in json.loads(raw)["data"]]
        self.assertEqual(strip(via), strip(direct))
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
            if not stream:    # the words of the message are each gateway's own
                direct = stack.direct.run(payload)
                self.assertEqual((result["status"], result["body"]["error"]["code"]),
                                 (direct["status"], direct["body"]["error"]["code"]))

    def test_reasoning_and_the_clients_tools_are_translated_both_ways(self):
        stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])})
        payload = {"model": "qwen", "tools": TOOLS, "messages": [{"role": "user", "content": "read it"}]}
        self.assertEqual(self.same(stack, payload)["status"], 200)
        streamed = dict(payload, stream=True)
        self.assertEqual(digest(stack.via.run(streamed)), digest(stack.direct.run(streamed)))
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

    def test_reasoning_can_be_a_field_of_its_own(self):
        stack = Stack(self, {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL])}, proxy_args=("--reasoning", "field"))
        payload = {"model": "qwen", "tools": TOOLS, "messages": [{"role": "user", "content": "read it"}]}
        message = stack.via.run(payload)["body"]["choices"][0]["message"]
        self.assertEqual((message["reasoning_content"], message["content"]), ("Plan it.\n", "Checking.\n\n"))
        deltas = [c["choices"][0]["delta"] for c in stack.via.run(dict(payload, stream=True))["body"] if c.get("choices")]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "Plan it.\n")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Checking.\n\n")
        self.assertEqual(sum("tool_calls" in d for d in deltas), 1)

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
        for path, body in (("/health", None), ("/v1/models", None), ("/v1/chat/completions",
                                                                     {"messages": [{"role": "user", "content": "hi"}]})):
            with self.subTest(path=path):
                self.assertEqual(http_call(url, path, body)[0], 503)


if __name__ == "__main__":
    unittest.main()
