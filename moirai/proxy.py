"""An OpenAI-compatible HTTP proxy in front of the gateway's native protocol (NATIVE_PROTOCOL.md).

    python3 -m moirai.proxy --socket PATH --port 8080

The gateway keeps its protocol lean and local; this program is the one that listens on the network. It translates an
OpenAI chat-completions request into one native `turn` and the turn's events into the OpenAI response (or its stream),
and answers `/v1/models`, `/health` and `/ready`. It owns the OpenAI shapes (messages, `tool_calls`, finish reasons,
errors and HTTP statuses), the bearer token, the allowed origins and CORS.

A request that names `moirai_session_id` ("new" or a 16-digit ID) is a managed turn, as it is on the gateway. Any other
request is stateless: the client replays its transcript. With `--stateless unmanaged` (the default for now) it is one
**unmanaged** turn (`messages[:-1]` as the history, the last message as the input), which is what the gateway's plain request
is. With `--stateless managed` the proxy maps it onto a managed conversation (class `Mapping`): it fingerprints the
transcript it sent to each conversation and the reply it got, and a request whose earlier messages match continues that
conversation with only its new tail; otherwise it starts a new conversation seeded with the transcript, and when the
gateway refuses that, it runs the request unmanaged as before. Filtering what a client replays comes later. The gateway's
other endpoints (conversations, events, approvals, metrics) are not passed on: they reveal the history, and the native
socket is where `moirai-chat` and the dashboard use them.

It imports nothing from the gateway: the frames below are the whole interface, so that it can be ported to C as it is.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import hmac
import ipaddress
import json
import os
import re
import signal
import socket
import struct
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL = 1
MAX_FRAME = 32 * 1024 * 1024
MAX_REQUEST_BYTES = 32 * 1024 * 1024
SESSION_ID = re.compile(r"^[0-9A-Fa-f]{16}$")
REASONING_MODES = ("think", "field")
STATELESS_MODES = ("unmanaged", "managed")


class Unavailable(Exception):
    """The gateway cannot be reached on its socket (it is not running, or went away mid-request)."""


class BadRequest(Exception):
    pass


# ---- the native protocol, from the client's side ----

def default_socket():
    root = os.environ.get("MOIRAI_PATH")
    if not root:
        suite = os.environ.get("MYTH_OF_ER_HOME")
        root = os.path.join(suite, ".moirai") if suite else "~/.moirai"
    return os.path.join(os.path.expanduser(root), "run", "moirai.sock")


def _read_exactly(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise Unavailable("the gateway closed the connection")
        data.extend(chunk)
    return bytes(data)


class Exchange:
    """One native exchange: a request frame out, then frames in until the gateway closes. `close()` before the end
    detaches (the gateway finishes the reply on its own)."""

    def __init__(self, path, request, timeout=None):
        self.pending = []
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.sock.settimeout(10)
            self.sock.connect(path)
            body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(body) > MAX_FRAME:
                raise BadRequest("the request is larger than the gateway takes")
            self.sock.sendall(struct.pack(">I", len(body)) + body)
            self.sock.settimeout(timeout)
        except (OSError, BadRequest) as error:
            self.close()
            if isinstance(error, BadRequest):
                raise
            raise Unavailable("the gateway is not available: %s" % error) from None

    def unread(self, frame):
        self.pending.append(frame)

    def frame(self):
        """The next frame, or None when the gateway has closed the connection."""
        if self.pending:
            return self.pending.pop()
        try:
            header = self.sock.recv(4)
            if not header:
                return None
            if len(header) < 4:
                header += _read_exactly(self.sock, 4 - len(header))
            length = struct.unpack(">I", header)[0]
            if not 0 < length <= MAX_FRAME:
                raise Unavailable("the gateway sent a bad frame")
            return json.loads(_read_exactly(self.sock, length).decode("utf-8"))
        except (OSError, ValueError) as error:
            raise Unavailable("the gateway is not available: %s" % error) from None

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class Gateway:
    def __init__(self, path):
        self.path = path
        self._default = None

    def unary(self, request):
        exchange = Exchange(self.path, dict({"v": PROTOCOL}, **request), 60)
        try:
            frame = exchange.frame()
        finally:
            exchange.close()
        if frame is None:
            raise Unavailable("the gateway closed the connection")
        return frame

    def turn(self, request):
        return Exchange(self.path, dict({"v": PROTOCOL, "op": "turn"}, **request))

    def default_model(self):
        if self._default is None:
            reply = self.unary({"op": "models"})
            if not reply.get("ok"):
                raise Unavailable("the gateway did not list its models")
            self._default = reply["default"]
        return self._default


# ---- OpenAI request to native turn ----

def _text(content, what):
    """The text of a message that takes none but text: a string or text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise BadRequest("only text, image_url and video_url message content is supported")
            kind = part.get("type")
            if kind != "text":
                raise BadRequest("pictures and videos are only accepted in user messages"
                                 if kind in ("image_url", "video_url")
                                 else "only text, image_url and video_url message content is supported")
            if not isinstance(part.get("text"), str):
                raise BadRequest("text content parts must contain a string")
            parts.append(part["text"])
        return "".join(parts)
    raise BadRequest("message content must be a string or an array of text parts")


def _user_content(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadRequest("message content must be a string or an array of text parts")
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            if not isinstance(part.get("text"), str):
                raise BadRequest("text content parts must contain a string")
            parts.append({"type": "text", "text": part["text"]})
        elif kind in ("image_url", "video_url"):
            url = part.get(kind)
            url = url.get("url") if isinstance(url, dict) else url
            parts.append({"type": "image" if kind == "image_url" else "video", "url": url})
        else:
            raise BadRequest("only text, image_url and video_url message content is supported")
    return parts


def _native_calls(calls):
    if not isinstance(calls, list) or not calls:
        raise BadRequest("tool_calls must be a non-empty array")
    result = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise BadRequest("each tool call needs a function name")
        arguments = function.get("arguments", "")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError as error:
                raise BadRequest("tool call arguments must be JSON: %s" % error) from None
        if not isinstance(arguments, dict):
            raise BadRequest("tool call arguments must be a JSON object")
        entry = {"name": function["name"], "arguments": arguments}
        if isinstance(call.get("id"), str):
            entry["id"] = call["id"]
        result.append(entry)
    return result


def native_message(message):
    if not isinstance(message, dict):
        raise BadRequest("each message must be an object")
    role = message.get("role")
    if role not in ("system", "developer", "user", "assistant", "tool"):
        raise BadRequest("unsupported message role: %s" % role)
    content = message.get("content")
    if role == "user":
        return {"role": "user", "content": _user_content(content)}
    if role == "assistant":
        if message.get("tool_calls") is not None and content is not None and not isinstance(content, str):
            raise BadRequest("assistant tool-call content must be a string or null")
        result = {"role": "assistant", "content": _text(content, role)}
        if message.get("tool_calls") is not None:
            result["tool_calls"] = _native_calls(message["tool_calls"])
        return result
    if role == "tool":
        call = message.get("tool_call_id")
        if not isinstance(call, str) or not call:
            raise BadRequest("tool messages require tool_call_id")
        return {"role": "tool", "call": call, "content": _text(content, role)}
    return {"role": "system", "content": _text(content, role)}    # developer is system


def native_tools(body):
    tools = body.get("tools", [])
    if not isinstance(tools, list):
        raise BadRequest("tools must be an array")
    result, names = [], set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise BadRequest("only function tools are supported")
        function = tool.get("function")
        if (not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]
                or function["name"] in names or not isinstance(function.get("parameters", {}), dict)):
            raise BadRequest("function tools require distinct names and object parameters")
        names.add(function["name"])
        entry = {"name": function["name"], "parameters": function.get("parameters", {})}
        if "description" in function:
            entry["description"] = function["description"]
        result.append(entry)
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none", "required") and not (
            isinstance(choice, dict) and choice.get("type") == "function"
            and isinstance(choice.get("function"), dict) and choice["function"].get("name") in names):
        raise BadRequest("invalid tool_choice")
    return [] if result and choice == "none" else result


def native_turn(body):
    """The native `turn` request for an OpenAI body, and whether it is a managed turn. Raises BadRequest."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty array")
    converted = [native_message(message) for message in messages]
    trailing = 0
    while trailing < len(converted) and converted[len(converted) - 1 - trailing]["role"] == "tool":
        trailing += 1
    if trailing:
        history = converted[:-trailing]
        entry = {"role": "tool_results", "results": [{"call": m["call"], "content": m["content"]}
                                                      for m in converted[-trailing:]]}
    elif converted[-1]["role"] == "user":
        history, entry = converted[:-1], converted[-1]
    else:
        raise BadRequest("the last message must come from the user or a tool")
    request = {"input": entry}
    model = body.get("model")
    if "model" in body:
        if not isinstance(model, str):
            raise BadRequest("model must be a string")
        request["model"] = model
    tools = native_tools(body)
    if tools:
        request["tools"] = tools
    kwargs = body.get("chat_template_kwargs", {})
    if not isinstance(kwargs, dict):
        raise BadRequest("chat_template_kwargs must be an object")
    thinking = kwargs.get("enable_thinking", body.get("enable_thinking"))
    effort = kwargs.get("reasoning_effort", body.get("reasoning_effort"))
    if thinking is not None:
        request["thinking"] = thinking
    if effort is not None:
        request["effort"] = effort
    managed = "moirai_session_id" in body
    if managed:
        session = body["moirai_session_id"]
        if not isinstance(session, str) or (session != "new" and not SESSION_ID.match(session)):
            raise BadRequest("moirai_session_id must be 'new' or a 16-digit session ID")
        refused = ("managed sessions require a model and one new user message "
                   "(or, with the client's tools, the results of the calls the model made)")
        if "model" not in body or history:
            raise BadRequest(refused)
        if trailing and session == "new":
            raise BadRequest("the results of tool calls belong to a conversation that made the calls, not to a new one")
        request["conversation"] = session
    elif history:
        request["history"] = history
    return request, managed


# ---- stateless requests onto managed conversations ----

def _canonical(message):
    """What identifies a native message when a client replays it: the parts a client does not change. A reply's reasoning
    (everything up to the last `</think>`) and its surrounding blank space are dropped, since clients differ in whether
    they send them back, and a text-only list of parts is its text."""
    role = message["role"]
    if role == "user":
        content = message["content"]
        if isinstance(content, list) and all(part["type"] == "text" for part in content):
            content = "".join(part["text"] for part in content)
        return [role, content]
    if role == "assistant":
        text = message["content"].rsplit("</think>", 1)[-1].strip()
        return [role, text, [[call.get("id"), call["name"], call["arguments"]] for call in message.get("tool_calls", [])]]
    if role == "tool":
        return [role, message["call"], message["content"]]
    return [role, message["content"]]


def _feed(hasher, message):
    hasher.update(json.dumps(_canonical(message), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8") + b"\n")


class Mapping:
    """A client that sends its whole transcript each time, served from managed conversations.

    `known` maps the fingerprint of a conversation as the client will replay it (model, then every message) to the
    conversation's ID and the number of canonical messages it holds. A request's earlier messages, fingerprinted the same
    way, find the conversation it continues; `expect_messages` makes the gateway refuse an append to one that changed since
    (another client, a restart), and every refusal falls back one step: continue, start a new conversation seeded with the
    transcript, run unmanaged. A fingerprint is used once: the conversation moves on with the reply, and a replayed or
    edited transcript starts a conversation of its own."""

    FALLBACK = ("conflict", "conversation_busy", "not_found", "unsupported", "invalid_request")

    def __init__(self, gateway, limit=1024):
        self.gateway = gateway
        self.limit = limit
        self.known = collections.OrderedDict()
        self.opened = None      # the conversation this proxy last used, which the gateway may still hold open
        self.running = set()    # conversations with a turn in flight: releasing one would wait for the reply
        self.attempts = 0       # requests sent to the gateway that have not been answered or given up
        self.lock = threading.Lock()

    @staticmethod
    def transcript(request):
        """The messages of an unmanaged turn's request, as the client sent them: the history, then the input."""
        entry = request["input"]
        if entry["role"] == "tool_results":
            tail = [{"role": "tool", "call": result["call"], "content": result["content"]} for result in entry["results"]]
        else:
            tail = [entry]
        return request.get("history", []), tail

    def plan(self, request, model):
        """The requests to try, in order, and the `Tracked` that records the outcome of a managed one."""
        history, tail = self.transcript(request)
        hasher = hashlib.sha256(json.dumps(model).encode("utf-8") + b"\n")
        for message in history:
            _feed(hasher, message)
        with self.lock:
            found = self.known.pop(hasher.hexdigest(), None)
        base = {key: value for key, value in request.items() if key != "history"}
        base["model"] = model
        attempts = []
        if found:
            attempts.append(dict(base, conversation=found[0], expect_messages=found[1]))
        if request["input"]["role"] != "tool_results":
            attempts.append(dict(base, conversation="new", **({"history": history} if history else {})))
        attempts.append(request)
        return attempts, Tracked(self, hasher, tail)

    def prepare(self, attempt):
        """A gateway holds one conversation open: release the one this proxy left there before another is used."""
        target = attempt.get("conversation")
        with self.lock:
            self.attempts += 1
            previous = self.opened
            if previous in self.running:
                previous = None
            else:
                self.opened = None
        if previous and previous != target:
            try:
                self.gateway.unary({"op": "conversation.release", "id": previous})
            except (Unavailable, BadRequest):
                pass    # not open any more (the gateway restarted, or another client took it)

    def started(self, conversation):
        with self.lock:
            self.opened = conversation
            self.running.add(conversation)

    def generating(self):
        """Whether a request other than the one asking is with the gateway."""
        with self.lock:
            return self.attempts > 1

    def finished(self, conversation):
        with self.lock:
            self.attempts -= 1
            self.running.discard(conversation)

    def remember(self, key, conversation, messages):
        with self.lock:
            self.known[key] = (conversation, messages)
            self.known.move_to_end(key)
            while len(self.known) > self.limit:
                self.known.popitem(last=False)


class Tracked:
    """The fingerprint of a managed turn's transcript so far, to finish with the reply."""

    def __init__(self, mapping, hasher, tail):
        self.mapping = mapping
        self.hasher = hasher
        self.tail = tail

    def done(self, reply, end):
        """The conversation now holds the tail and `reply` (an OpenAI assistant message): find it by that next time."""
        conversation, messages = end.get("conversation"), end.get("messages")
        if not isinstance(conversation, str) or not isinstance(messages, int):
            return
        try:
            assistant = native_message(reply)
        except BadRequest:
            return
        hasher = self.hasher.copy()
        for message in self.tail + [assistant]:
            _feed(hasher, message)
        self.mapping.remember(hasher.hexdigest(), conversation, messages)


# ---- native events to the OpenAI response ----

def finish_reason(finish):
    return {"length": "length", "tool_calls": "tool_calls"}.get(finish, "stop")


def error_response(error):
    """(status, body or None, extra headers) for a native error object."""
    code, message = error.get("code"), str(error.get("message", ""))
    if code in ("queue_full", "busy"):
        return (429 if code == "queue_full" else 503), None, [("Retry-After", str(error.get("retry_after", 1)))]
    if code == "context_length_exceeded":
        return 400, {"error": {"message": message, "type": "invalid_request_error", "param": "messages",
                               "code": "context_length_exceeded"}}, []
    status = {"invalid_request": 400, "unsupported": 400, "not_found": 404, "conversation_busy": 409, "conflict": 409,
              "shutting_down": 503, "engine_failed": 502}.get(code, 500 if code == "internal" else 502)
    return status, {"error": {"message": message, "type": "moirai_error"}}, []


class Reply:
    """What a turn's events say, in the OpenAI order. `reasoning` is "think" (the reasoning is content, ended by a
    `</think>` as the gateway's HTTP reply has it) or "field" (a `reasoning_content` field of its own)."""

    def __init__(self, reasoning):
        self.mode = reasoning
        self.thinking = False
        self.calls = 0
        self.sent = []          # what the client was sent, to know the reply it will replay
        self.sent_calls = []

    def content(self, kind, text):
        """The delta for a reasoning or text event, as a dict (possibly with several keys' worth in "think" mode)."""
        if kind == "reasoning":
            if self.mode == "field":
                return {"reasoning_content": text}
            self.thinking = True
            delta = {"content": text}
        elif self.thinking:
            self.thinking = False
            delta = {"content": "</think>\n\n" + text}
        else:
            delta = {"content": text}
        self.sent.append(delta["content"])
        return delta

    def warning(self, message):
        text = "\n[Memory warning: %s]\n" % message
        self.sent.append(text)
        return {"content": text}

    def message(self):
        """The assistant message a client replays for what it was sent."""
        message = {"role": "assistant", "content": "".join(self.sent) or None}
        if self.sent_calls:
            message["tool_calls"] = self.sent_calls
        return message

    def call(self, frame):
        entry = {"index": self.calls, "id": frame["id"], "type": "function",
                 "function": {"name": frame["name"], "arguments": json.dumps(frame["arguments"], ensure_ascii=True)}}
        self.calls += 1
        self.sent_calls.append({key: value for key, value in entry.items() if key != "index"})
        return entry


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    gateway: Gateway = None
    allowed_origins = None
    auth_token_env = None
    reasoning = "think"
    mapping = None      # a Mapping, with --stateless managed

    def log_message(self, fmt, *args):
        sys.stderr.write("moirai-proxy: " + fmt % args + "\n")

    # -- plumbing --

    def _headers(self, status, ctype="application/json", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        origin = self.headers.get("Origin")
        if self.allowed_origins is None:
            self.send_header("Access-Control-Allow-Origin", "*")
        elif origin in self.allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        for key, value in extra:
            self.send_header(key, value)

    def _json(self, status, body, extra=()):
        data = json.dumps(body).encode()
        self._headers(status, extra=[("Content-Length", str(len(data)))] + list(extra))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status, message):
        self._json(status, {"error": {"message": message, "type": "moirai_error"}})

    def _native_error(self, error):
        status, body, extra = error_response(error)
        if body is None:
            self._headers(status, extra=[("Content-Length", "0")] + extra)
            self.end_headers()
        else:
            self._json(status, body, extra)

    def _unavailable(self, error):
        self._error(503, str(error))

    def _security_allowed(self):
        origin = self.headers.get("Origin")
        if self.allowed_origins is not None and origin is not None and origin not in self.allowed_origins:
            self._error(403, "origin is not allowed")
            return False
        if self.auth_token_env is not None:
            token = os.environ.get(self.auth_token_env)
            if not token:
                self._error(503, "authentication is unavailable")
                return False
            supplied = self.headers.get("Authorization", "")
            if not supplied.startswith("Bearer "):
                self._error(401, "bearer authentication required")
                return False
            if not hmac.compare_digest(supplied[7:].encode(), token.encode()):
                self._error(403, "invalid bearer token")
                return False
        return True

    # -- endpoints --

    def do_OPTIONS(self):
        if not self._security_allowed():
            return
        self._headers(204, extra=[("Content-Length", "0")])
        self.end_headers()

    def do_GET(self):
        if not self._security_allowed():
            return
        path = self.path.split("?")[0].rstrip("/")
        try:
            if path in ("/health", ""):
                self.gateway.unary({"op": "hello"})    # a proxy whose gateway is gone is not healthy
                self._json(200, {"status": "ok"})
            elif path in ("/v1/models", "/models"):
                self._models()
            elif path in ("/ready", "/v1/moirai/readiness"):
                self._ready()
            else:
                self._error(404, "not found")
        except Unavailable as error:
            self._unavailable(error)

    def do_POST(self):
        if not self._security_allowed():
            return
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return self._error(404, "not found")
        try:
            self._chat()
        except Unavailable as error:
            self._unavailable(error)

    def _models(self):
        reply = self.gateway.unary({"op": "models"})
        if not reply.get("ok"):
            return self._native_error(reply["error"])
        created = int(time.time())
        self._json(200, {"object": "list", "data": [
            {"id": model["id"], "object": "model", "created": created, "owned_by": "moirae",
             "moirai": {"capabilities": model["capabilities"]}} for model in reply["models"]]})

    def _ready(self):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        request = {"op": "ready"}
        if "model" in query:
            request["model"] = query["model"][0]
        reply = self.gateway.unary(request)
        if not reply.get("ok"):
            return self._native_error(reply["error"])
        state = {key: value for key, value in reply.items() if key != "ok"}
        self._json(200 if state["ready"] else 503, state)

    # -- chat completions --

    def _chat(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise BadRequest("request body must be between 1 byte and 32 MiB")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise BadRequest("the request body must be a JSON object")
            request, managed = native_turn(body)
        except (BadRequest, ValueError) as error:
            return self._error(400, "bad request: %s" % error)
        model = body.get("model") or self.gateway.default_model()
        mapping = self.mapping if self.mapping is not None and not managed else None
        attempts, tracked = mapping.plan(request, model) if mapping else ([request], None)
        for index, attempt in enumerate(attempts):
            last = index == len(attempts) - 1
            if mapping:
                mapping.prepare(attempt)
            exchange = conversation = None
            try:
                exchange = self.gateway.turn(attempt)
                first = exchange.frame()
                if first is None:
                    raise Unavailable("the gateway closed the connection")
                if first.get("event") == "error":
                    error = first["error"]
                    if mapping and error.get("code") == "conversation_busy" and mapping.generating():
                        # The gateway holds one conversation at a time and is answering another chat: wait, as for a queue.
                        error = {"code": "queue_full", "retry_after": 1, "message": "the gateway is answering another conversation"}
                    elif not last and error.get("code") in Mapping.FALLBACK:
                        continue
                    return self._native_error(error)
                conversation = first.get("conversation") if first.get("event") == "started" else None
                if conversation and mapping:
                    mapping.started(conversation)
                if conversation:
                    # A turn can fail right after it started (a prompt that does not fit): that is still a status.
                    second = exchange.frame()
                    if second is None:
                        raise Unavailable("the gateway closed the connection before the end of the reply")
                    if second.get("event") == "error":
                        return self._native_error(second["error"])
                    exchange.unread(second)
                tracking = tracked if conversation and mapping else None
                if body.get("stream"):
                    self._stream(exchange, first, model, managed or bool(tracking), tracking)
                else:
                    self._complete(exchange, first, model, managed, tracking)
                return
            except BadRequest as error:
                return self._error(400, "bad request: %s" % error)
            finally:
                if exchange:
                    exchange.close()    # before the end, this detaches: the gateway finishes the reply on its own
                if mapping:
                    mapping.finished(conversation)

    @staticmethod
    def _frames(exchange, first):
        frame = first
        while frame is not None:
            yield frame
            if frame.get("event") in ("end", "error"):
                return
            frame = exchange.frame()
        raise Unavailable("the gateway closed the connection before the end of the reply")

    def _complete(self, exchange, first, model, managed, tracking=None):
        reply = Reply(self.reasoning)
        text, reasoning, calls, session, finish, end = [], [], [], None, "stop", None
        try:
            for frame in self._frames(exchange, first):
                event = frame.get("event")
                if event == "started":
                    session = frame["conversation"]
                elif event == "reasoning":
                    reasoning.append(frame["text"])
                elif event == "text":
                    text.append(frame["text"])
                elif event == "warning":
                    text.append("\n[Memory warning: %s]\n" % frame["message"])
                elif event == "tool_call":
                    calls.append({key: value for key, value in reply.call(frame).items() if key != "index"})
                elif event == "end":
                    finish, end = frame["finish"], frame
                elif event == "error":
                    return self._native_error(frame["error"])
        except Unavailable as error:
            return self._error(502, str(error))
        content = "".join(text)
        message = {"role": "assistant", "content": None}
        if reasoning:
            joined = "".join(reasoning)
            if self.reasoning == "field":
                message["reasoning_content"] = joined
            else:
                content = joined + ("</think>\n\n" + content if content else "")
        message["content"] = content or None
        if calls:
            message["tool_calls"] = calls
        response = {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                    "model": model, "choices": [{"index": 0, "message": message,
                                                 "finish_reason": "tool_calls" if calls else finish_reason(finish)}]}
        extra = []
        if session is not None:
            if tracking:
                extra.append(("X-Moirai-Session-Id", session))
            elif managed:
                response["moirai_session_id"] = session
        if tracking and end:
            tracking.done(message, end)
        self._json(200, response, extra)

    def _chunk(self, cid, model, delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    def _stream(self, exchange, first, model, managed, tracking=None):
        cid = "chatcmpl-" + uuid.uuid4().hex
        extra = [("Cache-Control", "no-cache"), ("Connection", "close")]
        if first.get("event") == "started" and managed:
            extra.append(("X-Moirai-Session-Id", first["conversation"]))
        self._headers(200, "text/event-stream", extra)
        self.end_headers()
        self.close_connection = True

        def emit(obj, comment=False):
            data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.wfile.write((b"" if comment else b"data: ") + data + b"\n\n")
            self.wfile.flush()

        reply = Reply(self.reasoning)
        try:
            emit(self._chunk(cid, model, {"role": "assistant", "content": ""}))
            for frame in self._frames(exchange, first):
                event = frame.get("event")
                if event in ("reasoning", "text"):
                    if frame["text"]:
                        emit(self._chunk(cid, model, reply.content(event, frame["text"])))
                elif event == "warning":
                    emit(self._chunk(cid, model, reply.warning(frame["message"])))
                elif event == "tool_call":
                    emit(self._chunk(cid, model, {"tool_calls": [reply.call(frame)]}))
                elif event == "progress":
                    emit(b": moirai-progress " + json.dumps({k: v for k, v in frame.items()
                                                              if k not in ("event", "kind")}).encode(), comment=True)
                elif event == "end":
                    if tracking:
                        tracking.done(reply.message(), frame)
                    emit(self._chunk(cid, model, {}, finish_reason(frame["finish"])))
                elif event == "error":
                    emit(error_response(frame["error"])[1] or {"error": {"message": frame["error"].get("message", "")}})
            emit(b"[DONE]")
        except Unavailable as error:
            try:
                emit({"error": {"message": str(error)}})
                emit(b"[DONE]")
            except OSError:
                pass
        except OSError:
            pass    # the client went away: closing the exchange detaches the gateway's reply


# ---- running it ----

def _validate_exposure(host, auth_env, allowed_origins):
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if loopback:
        return
    if auth_env is None or not os.environ.get(auth_env):
        raise ValueError("a non-loopback host requires an authentication token variable with a non-empty value")
    if not allowed_origins:
        raise ValueError("a non-loopback host requires allowed origins")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai-proxy", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", help="a gateway's JSON configuration, for its host, port, allowed_origins, "
                                         "auth_token_env, socket and stateless")
    parser.add_argument("--socket", help="the gateway's native socket (default: $MOIRAI_PATH/run/moirai.sock)")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--allowed-origin", action="append", dest="origins", metavar="ORIGIN",
                        help="an origin a web page may call from (repeatable; none: any origin on a loopback host)")
    parser.add_argument("--auth-token-env", metavar="VAR", help="the environment variable that holds the bearer token")
    parser.add_argument("--stateless", choices=STATELESS_MODES,
                        help="how a request that replays its transcript is run: unmanaged (default): one plain turn "
                             "each; managed: continue the managed conversation the transcript extends, else start one "
                             "seeded with it, else run unmanaged")
    parser.add_argument("--reasoning", choices=REASONING_MODES,
                        help="think: the reasoning is content ended by </think>, as the gateway's HTTP reply has it "
                             "(default); field: a reasoning_content field of its own")
    args = parser.parse_args(argv)
    config = {}
    if args.config:
        try:
            with open(args.config, encoding="utf-8") as source:
                config = json.load(source)
            if not isinstance(config, dict):
                raise ValueError("the configuration must be a JSON object")
        except (OSError, ValueError) as error:
            parser.error("invalid configuration: %s" % error)
    socket_path = args.socket or config.get("socket")
    socket_path = default_socket() if socket_path in (None, "default") else os.path.expanduser(socket_path)
    host = args.host or config.get("host", "127.0.0.1")
    port = args.port or config.get("port", 8080)
    origins = args.origins if args.origins is not None else config.get("allowed_origins")
    auth_env = args.auth_token_env or config.get("auth_token_env")
    try:
        _validate_exposure(host, auth_env, origins)
    except ValueError as error:
        parser.error("invalid host configuration: %s" % error)
    Handler.gateway = Gateway(socket_path)
    Handler.allowed_origins = origins
    Handler.auth_token_env = auth_env
    Handler.reasoning = args.reasoning or "think"
    stateless = args.stateless or config.get("stateless", "unmanaged")
    if stateless not in STATELESS_MODES:
        parser.error("invalid configuration: stateless must be one of %s" % ", ".join(STATELESS_MODES))
    Handler.mapping = Mapping(Handler.gateway) if stateless == "managed" else None
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True

    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
        print("moirai-proxy: listening on http://%s:%d/v1, for the gateway at %s" % (host, port, socket_path),
              file=sys.stderr)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
