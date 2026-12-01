"""OpenAI-compatible HTTP gateway so local chat UIs can talk to Moirae."""
from __future__ import annotations

import argparse
import json
import hmac
import os
import queue
import re
import select
import signal
import socket
import sys
import time
import uuid
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .coordinator import (
    BusyError, ContextLengthError, Coordinator, EngineError, QueueFullError, QueueTimeoutError,
)
from . import approvals, conversation_api, images, model_registry, settings
from .chat_templates import CATALOG, QWEN3_5_EFFORT, capabilities
from .config import load as load_config, validate_host
from .mcp_orchestration import MAX_RESULT_BYTES
from .ownership import OwnershipError

_THINK = re.compile(r"^</?think>$")
MAX_REQUEST_BYTES = 32 * 1024 * 1024  # room for a few base64 pictures (images.MAX_IMAGES, MAX_IMAGE_BYTES)


def message_text(content, pictures=False):
    """A message's text. With `pictures`, an `image_url` or `video_url` part (a base64 data URL) is a marker
    (images.py)."""
    if isinstance(content, str):
        return images.clean(content)
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("only text, image_url and video_url message content is supported")
            kind = part.get("type")
            if kind in ("image_url", "video_url") and pictures:
                url = part.get(kind)
                url = url.get("url") if isinstance(url, dict) else url
                try:
                    if kind == "image_url":
                        parts.append(images.add(images.decode_url(url)))
                    else:
                        parts.append(images.add(images.decode_video_url(url), video=True))
                except images.ImageError as exc:
                    raise ValueError(str(exc)) from exc
                continue
            if kind != "text":
                raise ValueError("pictures and videos are only accepted in user messages"
                                 if kind in ("image_url", "video_url")
                                 else "only text, image_url and video_url message content is supported")
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("text content parts must contain a string")
            parts.append(images.clean(text))
        return "".join(parts)
    raise ValueError("message content must be a string or an array of text parts")


def _client_calls(calls):
    """The calls of an assistant message as the JSON of a "tool_calls" message: [{"name", "arguments"}]."""
    if not isinstance(calls, list) or not calls:
        raise ValueError("tool_calls must be a non-empty array")
    result = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError("each tool call needs a function name")
        arguments = function.get("arguments", "")
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must be a JSON object")
        result.append({"name": function["name"], "arguments": arguments})
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def chat_messages(messages, structured=False):
    """The request's messages as (role, text) pairs.

    A tool result is a user message holding its JSON, which the models that take client-owned tools through that
    framing read back. With `structured` (the Qwen3.8 template, which has the roles itself) it is a "tool" message,
    and the calls of an assistant message follow it as a "tool_calls" message.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    result = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("unsupported message role: %s" % role)
        content = message.get("content")
        if role == "assistant" and message.get("tool_calls") is not None:
            if content is not None and not isinstance(content, str):
                raise ValueError("assistant tool-call content must be a string or null")
            result.append(("assistant", images.clean(content or "")))
            if structured:
                result.append(("tool_calls", _client_calls(message["tool_calls"])))
        elif role == "tool":
            tool_id = message.get("tool_call_id")
            if not isinstance(tool_id, str) or not tool_id:
                raise ValueError("tool messages require tool_call_id")
            payload = json.dumps({
                "tool_call_id": tool_id,
                "content": message_text(content),
            }, ensure_ascii=True)
            if len(payload.encode("utf-8")) > MAX_RESULT_BYTES:
                raise ValueError("tool result exceeds 256 KiB")
            result.append(("tool", message_text(content)) if structured else ("user", payload))
        else:
            result.append((role, message_text(content, role == "user")))
    if result[-1][0] != "user" and not (structured and result[-1][0] == "tool"):
        raise ValueError("the last message must come from the user or a tool")
    names = [name for _, content in result for name in images.names(content)]
    if len(names) > images.MAX_IMAGES:
        raise ValueError("a request takes at most %d pictures and videos" % images.MAX_IMAGES)
    if sum(images.is_video_name(name) for name in names) > images.MAX_VIDEOS:
        raise ValueError("a request takes at most %d videos" % images.MAX_VIDEOS)
    return result


def client_tools(body):
    tools = body.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    normalized = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("only function tools are supported")
        function = tool.get("function")
        if (not isinstance(function, dict) or
                not isinstance(function.get("name"), str) or
                not function["name"] or function["name"] in names or
                not isinstance(function.get("parameters", {}), dict)):
            raise ValueError("function tools require distinct names and object parameters")
        names.add(function["name"])
        normalized.append(tool)
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none", "required") and not (
            isinstance(choice, dict) and choice.get("type") == "function"
            and isinstance(choice.get("function"), dict)
            and choice["function"].get("name") in names):
        raise ValueError("invalid tool_choice")
    if normalized and choice == "none":
        return []
    return normalized


def reasoning_options(body):
    """The request's (thinking, effort) for a model with a switchable reasoning mode; None where absent.

    Both are read from the top level of the body or from `chat_template_kwargs`, which is where
    Qwen's own tooling puts `enable_thinking`.
    """
    kwargs = body.get("chat_template_kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    thinking = kwargs.get("enable_thinking", body.get("enable_thinking"))
    effort = kwargs.get("reasoning_effort", body.get("reasoning_effort"))
    if thinking is not None and not isinstance(thinking, bool):
        raise ValueError("enable_thinking must be true or false")
    if effort is not None and (not isinstance(effort, str) or effort not in QWEN3_5_EFFORT):
        raise ValueError("reasoning_effort must be one of %s" % ", ".join(QWEN3_5_EFFORT))
    return thinking, effort


def visible(events):
    """Text pieces of a reply; keeps <think> markers so UIs can fold reasoning. A tool call is a dict with its
    `index` among the reply's calls, which a streamed delta needs to tell them apart."""
    calls = 0
    for event in events:
        if event[0] == "text":
            yield event[1], None
        elif event[0] == "client_tool_call":
            yield {"tool_calls": [dict(event[1], index=calls)]}, None
            calls += 1
        elif event[0] == "control" and _THINK.match(event[1]):
            yield event[1], None
        elif event[0] == "warning":
            yield "\n[Memory warning: %s]\n" % event[1], None
        elif event[0] == "end":
            yield "", event[1]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    coordinator: Coordinator = None
    default_model = None
    allowed_origins = None
    auth_token_env = None
    events = None  # the EventBus of GET /v1/moirai/events: wake-ups and tool calls
    approvals = None  # the ApprovalRegistry of /v1/moirai/approvals
    def log_message(self, fmt, *args):
        sys.stderr.write("moirai: " + fmt % args + "\n")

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

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self._headers(status, extra=[("Content-Length", str(len(data)))])
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status, message):
        self._json(status, {"error": {"message": message, "type": "moirai_error"}})

    def _context_error(self, exc):
        self._json(400, {"error": {
            "message": "the prompt does not fit the model's context window: " + str(exc),
            "type": "invalid_request_error", "param": "messages",
            "code": "context_length_exceeded"}})

    def do_OPTIONS(self):
        if not self._security_allowed():
            return
        self._headers(204, extra=[("Content-Length", "0")])
        self.end_headers()

    def do_GET(self):
        if not self._security_allowed():
            return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", ""):
            self._json(200, {"status": "ok"})
        elif path in ("/v1/models", "/models"):
            created = int(time.time())
            self._json(200, {"object": "list", "data": [
                {"id": name, "object": "model", "created": created, "owned_by": "moirae",
                 "moirai": {"capabilities": capabilities(
                     config.get("chat_template", name))}}
                for name, config in self.coordinator.models.items()]})
        elif path == "/v1/moirai/session":
            self._json(200, {"session": self.coordinator.current()})
        elif path == "/v1/moirai/conversations" or path.startswith("/v1/moirai/conversations/"):
            self._conversations(path)
        elif path == "/v1/moirai/metrics":
            self._json(200, {"metrics": self.coordinator.metrics()})
        elif path == "/v1/moirai/events":
            self._events()
        elif path == "/v1/moirai/approvals" or re.fullmatch(r"/v1/moirai/approvals/[0-9A-Fa-f]{16}", path):
            self._approval(path, None)
        elif path in ("/ready", "/v1/moirai/readiness"):
            self._readiness()
        else:
            self._error(404, "not found")

    def do_POST(self):
        if not self._security_allowed():
            return
        path = self.path.split("?")[0].rstrip("/")
        release = re.fullmatch(r"/v1/moirai/sessions/([0-9A-Fa-f]{16})/release", path)
        if release:
            return self._release(release.group(1))
        suspend = re.fullmatch(r"/v1/moirai/sessions/([0-9A-Fa-f]{16})/suspend", path)
        if suspend:
            return self._suspend(suspend.group(1))
        title = re.fullmatch(r"/v1/moirai/sessions/([0-9A-Fa-f]{16})/title", path)
        if title:
            return self._set_title(title.group(1))
        if path == "/v1/moirai/approvals" or re.fullmatch(r"/v1/moirai/approvals/[0-9A-Fa-f]{16}", path):
            return self._approval(path, self._small_body())
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return self._error(404, "not found")
        return self._chat_completion()

    def _security_allowed(self):
        origin = self.headers.get("Origin")
        if self.allowed_origins is not None and origin is not None:
            if origin not in self.allowed_origins:
                self._error(403, "origin is not allowed")
                return False
        if self.auth_token_env is not None:
            token = os.environ.get(self.auth_token_env)
            if not token:
                self._error(503, "authentication is unavailable")
                return False
            expected = token.encode()
            supplied = self.headers.get("Authorization", "")
            if not supplied.startswith("Bearer "):
                self._error(401, "bearer authentication required")
                return False
            if not hmac.compare_digest(supplied[7:].encode(), expected):
                self._error(403, "invalid bearer token")
                return False
        return True

    def _conversations(self, path):
        """The conversation list and one conversation's messages (see conversation_api.py). A web page's request is
        refused unless its origin was allowed: the history is private, and a page can reach a local gateway."""
        if self.headers.get("Origin") is not None and not (
                self.allowed_origins is not None and self.headers.get("Origin") in self.allowed_origins):
            return self._error(403, "conversations are not served to a browser page whose origin is not allowed")
        active = self.coordinator.active_conversation()
        if path == "/v1/moirai/conversations":
            limit = conversation_api.clamp_limit(
                urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("limit", [None])[0])
            return self._json(200, {"conversations": conversation_api.listing(
                self.coordinator.ownership_root, limit, active)})
        found = conversation_api.detail(self.coordinator.ownership_root, path.rsplit("/", 1)[1], active)
        if found is None:
            return self._error(404, "no such conversation")
        return self._json(200, found)

    def _small_body(self):
        """The JSON object of a small POST, or None when it is not one."""
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 64 * 1024:
                return None
            body = json.loads(self.rfile.read(length))
        except (ValueError, OSError):
            return None
        return body if isinstance(body, dict) else None

    def _approval(self, path, body):
        """Approvals of a client's tool calls (see approvals.py). The answer lets a command run on the client's machine,
        so a web page's request is refused unless its origin was allowed."""
        if self.headers.get("Origin") is not None and not (
                self.allowed_origins is not None and self.headers.get("Origin") in self.allowed_origins):
            return self._error(403, "approvals are not served to a browser page whose origin is not allowed")
        if self.approvals is None:
            return self._error(404, "approvals are not available")
        key = path.rsplit("/", 1)[1] if path != "/v1/moirai/approvals" else None
        try:
            if self.command == "GET":
                if key is None:
                    return self._json(200, {"approvals": self.approvals.pending()})
                wait = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("wait", ["0"])[0]
                return self._json(200, self.approvals.get(key, float(wait) if wait.replace(".", "", 1).isdigit() else 0))
            if body is None:
                return self._error(400, "bad request: a JSON object is required")
            if key is None:
                entry = self.approvals.request(body.get("conversation", ""), body.get("tool", ""),
                                               body.get("summary", ""), body.get("detail", ""),
                                               body.get("can_suspend", False))
                return self._json(201, entry)
            return self._json(200, self.approvals.decide(key, body.get("decision"), body.get("by", "")))
        except approvals.ApprovalError as error:
            if error.entry is not None:
                return self._json(error.status, {"error": {"message": str(error), "type": "moirai_error"},
                                                 "approval": error.entry})
            return self._error(error.status, str(error))

    def _events(self):
        """Server-sent events of the gateway: a model's wake-up and what it answered, and each tool call and its
        result (?conversation=ID filters)."""
        if self.events is None:
            return self._error(404, "events are not available")
        wanted = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("conversation", [None])[0]
        if wanted is not None and not re.fullmatch(r"[0-9A-Fa-f]{16}", wanted):
            return self._error(400, "conversation must be a 16-digit session ID")
        subscriber = self.events.subscribe()
        try:
            self._headers(200, "text/event-stream", [("Cache-Control", "no-cache"), ("Connection", "close")])
            self.end_headers()
            self.close_connection = True
            self.wfile.write(b": moirai events\n\n")
            self.wfile.flush()
            while True:
                try:
                    event = subscriber.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")  # also how a closed connection is noticed
                    self.wfile.flush()
                    continue
                if wanted is not None and event.get("conversation") != wanted.upper():
                    continue
                self.wfile.write(("id: %d\nevent: %s\ndata: %s\n\n" % (
                    event["sequence"], event["type"], json.dumps(event))).encode())
                self.wfile.flush()
        except OSError:
            pass
        finally:
            self.events.unsubscribe(subscriber)

    def _release(self, session_id):
        self.close_connection = True
        try:
            self.coordinator.release(session_id)
        except OwnershipError as exc:
            return self._error(409, str(exc))
        except OSError as exc:
            return self._error(500, str(exc))
        return self._json(200, {"status": "released"})

    def _suspend(self, session_id):
        try:
            self.coordinator.suspend(session_id)
        except OwnershipError as exc:
            return self._error(409, str(exc))
        except OSError as exc:
            return self._error(500, str(exc))
        return self._json(200, {"status": "suspended"})

    def _readiness(self):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        requested = query.get("model", [None])[0]
        if requested is not None and requested not in self.coordinator.models:
            return self._error(404, "unknown model: " + requested)
        state = self.coordinator.readiness(requested)
        return self._json(200 if state["ready"] else 503, state)

    def _set_title(self, session_id):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self.coordinator.set_title(session_id, body["title"])
        except (ValueError, KeyError, TypeError) as exc:
            return self._error(400, "bad request: %s" % exc)
        except OwnershipError as exc:
            return self._error(409, str(exc))
        except OSError as exc:
            return self._error(500, str(exc))
        return self._json(200, {"status": "updated"})

    def _chat_completion(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("request body must be between 1 byte and 32 MiB")
            body = json.loads(self.rfile.read(length))
            messages = chat_messages(body.get("messages"))
            tools = client_tools(body)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return self._error(400, "bad request: %s" % exc)
        model = self._model(body)
        if model is None:
            return
        if tools and not capabilities(self.coordinator.models[model].get("chat_template", model))["client_tools"]:
            return self._error(400, "client-owned tools are not supported by model " + model)
        style = CATALOG.get(self.coordinator.models[model].get("chat_template", model), {}).get("style")
        # Qwen3.8 has the roles itself; Granite-H and RWKV-7 keep the calls and results of a managed conversation
        # as the same roles, to write them again whenever the conversation is replayed.
        if style == "qwen3_5" or (tools and "moirai_session_id" in body and style in ("granite_h", "rwkv")):
            try:
                messages = chat_messages(body.get("messages"), structured=True)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                return self._error(400, "bad request: %s" % exc)
        if (not capabilities(self.coordinator.models[model].get("chat_template", model))["vision"]
                and any(images.names(content) for _, content in messages)):
            return self._error(400, "model %s does not take pictures or videos" % model)
        try:
            session_id = self._session_id(body, model, messages, tools)
        except ValueError as exc:
            return self._error(400, str(exc))
        thinking = effort = None
        template = self.coordinator.models[model].get("chat_template", model)
        if capabilities(template)["reasoning_control"]:
            try:
                thinking, effort = reasoning_options(body)
            except ValueError as exc:
                return self._error(400, "bad request: %s" % exc)
            if not CATALOG[template].get("reasoning_effort", True):
                effort = None  # the template has no reasoning effort: it is a value like any other it ignores
        return self._generate_response(body, model, messages, session_id, tools, thinking, effort)

    def _model(self, body):
        model = body.get("model", self.default_model)
        if not isinstance(model, str):
            self._error(400, "model must be a string")
            return None
        if model not in self.coordinator.models:
            self._error(404, "unknown model: " + model)
            return None
        return model

    def _session_id(self, body, model, messages, client_tools=()):
        if "moirai_session_id" not in body:
            return None
        session_id = body.get("moirai_session_id")
        if (not isinstance(session_id, str)
                or (session_id != "new" and not re.fullmatch(r"[0-9A-Fa-f]{16}", session_id))):
            raise ValueError("moirai_session_id must be 'new' or a 16-digit session ID")
        # A reply that called the client's tools is answered with their results, all of them and nothing else.
        results = (bool(messages) and all(role == "tool" for role, _ in messages) and client_tools
                   and CATALOG.get(self.coordinator.models[model].get("chat_template", model), {}).get("style")
                   in ("qwen3_5", "granite_h", "rwkv"))
        if results and session_id == "new":
            raise ValueError("the results of tool calls belong to a conversation that made the calls, not to a new one")
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in body.get("messages") or ()) and not results:
            raise ValueError("managed sessions require a model and one new user message "
                             "(or, with the client's tools, the results of the calls the model made)")
        if "model" not in body or not (len(messages) == 1 and messages[0][0] == "user" or results):
            raise ValueError("managed sessions require a model and one new user message "
                             "(or, with the client's tools, the results of the calls the model made)")
        if not self.coordinator.models[model].get("shutdown"):
            raise ValueError("managed sessions require a configured shutdown command")
        return session_id

    def _generate_response(self, body, model, messages, session_id, tools=(), thinking=None, effort=None):
        started = time.monotonic()
        try:
            with self.coordinator.admission(self._client_cancelled):
                generation = self.coordinator.generate(
                    model, messages, session_id, tools or None, _admitted=True,
                    thinking=thinking, effort=effort, progress=self._send_progress)
                try:
                    if session_id is not None:
                        try:
                            session_id = next(generation)[1]
                        except OwnershipError as exc:
                            return self._error(409, str(exc))
                        except ContextLengthError as exc:
                            return self._context_error(exc)
                        except (EngineError, OSError) as exc:
                            return self._error(502, str(exc))
                    events = self._timed_events(visible(generation), started)
                    if body.get("stream"):
                        self._stream(model, events, session_id)
                    else:
                        self._complete(model, events, session_id)
                finally:
                    generation.close()
        except QueueFullError:
            self._headers(429, extra=[
                ("Content-Length", "0"), ("Retry-After", "1")])
            self.end_headers()
        except (BusyError, QueueTimeoutError):
            self._headers(503, extra=[
                ("Content-Length", "0"), ("Retry-After", "1")])
            self.end_headers()
        except EngineError as exc:
            return self._error(503, str(exc))

    def _timed_events(self, events, started):
        first = True
        for event in events:
            if first:
                self.coordinator.note_first_event(started)
                first = False
            yield event

    def _client_cancelled(self):
        if not select.select([self.connection], [], [], 0)[0]:
            return False
        try:
            return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _chunk(self, cid, model, delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    @staticmethod
    def _finish(reason):
        return "length" if reason == "ETB" else "tool_calls" if reason == "TOOL" else "stop"

    def _complete(self, model, events, session_id=None):
        text, reason, tool_calls = [], "ETX", []
        try:
            for piece, end in events:
                if isinstance(piece, dict):
                    tool_calls.extend({key: value for key, value in call.items() if key != "index"}
                                      for call in piece["tool_calls"])
                else:
                    text.append(piece)
                reason = end or reason
        except OwnershipError as exc:
            return self._error(409, str(exc))
        except ContextLengthError as exc:
            return self._context_error(exc)
        except (EngineError, OSError) as exc:
            return self._error(502, str(exc))
        if reason == "CAN":
            return self._error(502, "the backend failed while generating")
        message = {"role": "assistant", "content": "".join(text) or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        response = {
            "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if tool_calls else self._finish(reason)}]}
        if session_id is not None:
            response["moirai_session_id"] = session_id
        self._json(200, response)

    def _stream(self, model, events, session_id=None):
        cid = "chatcmpl-" + uuid.uuid4().hex
        self._stream_headers(session_id)
        self.end_headers()
        self.close_connection = True
        alive = True

        def emit(obj, comment=False):
            nonlocal alive
            if alive:
                try:
                    self.wfile.write((b"" if comment else b"data: ") + (obj if isinstance(obj, bytes)
                                                                       else json.dumps(obj).encode()) + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    alive = False  # keep draining so the session is released

        emit(self._chunk(cid, model, {"role": "assistant", "content": ""}))
        self._stream_progress = lambda fields: emit(b": moirai-progress " + json.dumps(fields).encode(), comment=True)
        try:
            for piece, end in events:
                if end is not None:
                    if end == "CAN":
                        emit({"error": {"message": "the backend failed while generating"}})
                    emit(self._chunk(cid, model, {}, self._finish(end)))
                elif isinstance(piece, dict):
                    emit(self._chunk(cid, model, piece))
                elif piece:
                    emit(self._chunk(cid, model, {"content": piece}))
        except ContextLengthError as exc:
            emit({"error": {"message": str(exc), "type": "invalid_request_error",
                            "param": "messages", "code": "context_length_exceeded"}})
        except (EngineError, OwnershipError, OSError) as exc:
            emit({"error": {"message": str(exc)}})
        self._stream_progress = None
        emit(b"[DONE]")
        if not alive:
            self.coordinator.note_disconnect_drained()

    _stream_progress = None

    def _send_progress(self, fields):
        """Gives a streaming request's client the progress of a compaction (a request that is not streamed has none)."""
        if self._stream_progress is not None:
            self._stream_progress(fields)

    def _stream_headers(self, session_id):
        headers = [("Cache-Control", "no-cache"), ("Connection", "close")]
        if session_id is not None:
            headers.append(("X-Moirai-Session-Id", session_id))
        self._headers(200, "text/event-stream", headers)


def _list_models(prefix):
    entries = model_registry.status(prefix)
    width = max(len(entry["id"]) for entry in entries)
    for entry in entries:
        features = ",".join(name for name, enabled in entry["capabilities"].items()
                            if enabled) or "chat"
        state = "installed" if entry["installed"] else "missing " + ", ".join(
            entry["missing"][:3]) + (" ..." if len(entry["missing"]) > 3 else "")
        print("%-*s  %-9s  %s  [%s]" % (width, entry["id"], entry["precision"],
                                        state, features))
    installed = sum(entry["installed"] for entry in entries)
    print("%d of %d models installed under %s" % (
        installed, len(entries), os.path.expanduser(prefix)), file=sys.stderr)
    return 0


def _discover(prefix):
    models = model_registry.discover(prefix)
    if not models:
        print("moirai: no installed models found under %s" % os.path.expanduser(prefix),
              file=sys.stderr)
        return 1
    print(json.dumps({
        "default_model": next(iter(models)),
        "session_root": prefix.rstrip("/") + "/session",
        "ready_timeout": 900, "reply_timeout": 600,
        "models": models,
    }, indent=2, ensure_ascii=False))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai", description=__doc__)
    parser.add_argument("--config", help="JSON file; see moirai.example.json")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--socket", nargs="?", const="default", metavar="PATH",
                        help="also serve the native protocol (NATIVE_PROTOCOL.md) on a Unix socket: PATH, or with no "
                             "value $MOIRAI_PATH/run/moirai.sock (the configuration's `socket` says the same)")
    parser.add_argument("--check-config", action="store_true",
                        help="validate configuration without starting a model or server")
    parser.add_argument("--prefix",
                        help="Moirae install prefix used by --list-models and --discover "
                             "(default: $MOIRAE_PATH, else .moirae under $MYTH_OF_ER_HOME, else ~/.moirae)")
    parser.add_argument("--list-models", action="store_true",
                        help="show every supported model and what is installed")
    parser.add_argument("--discover", action="store_true",
                        help="print a configuration for the installed models and exit")
    parser.add_argument("--print-config", action="store_true",
                        help="print the configuration with MOIRAI_BUILTIN_MCP applied, as canonical JSON, and exit")
    args = parser.parse_args(argv)
    if args.list_models or args.discover:
        try:
            prefix = args.prefix or model_registry.default_prefix()
        except ValueError as exc:
            parser.error(str(exc))
        return _list_models(prefix) if args.list_models else _discover(prefix)
    if not args.config:
        parser.error("--config is required to run the gateway")
    if args.print_config:
        try:
            with open(args.config, encoding="utf-8") as source:
                config = json.load(source)
            if isinstance(config, dict) and isinstance(config.get("models"), dict):
                settings.apply_builtin_mcp(config)
        except (OSError, ValueError) as exc:
            parser.error("invalid configuration: %s" % exc)
        print(json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
        return 0
    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error("invalid configuration: %s" % exc)
    if args.check_config:
        print("configuration is valid: %s" % args.config)
        return 0
    coordinator = Coordinator(
        config["models"], config.get("session_root"),
        config.get("ready_timeout", 900), config.get("reply_timeout", 600),
        config.get("ownership_root"),
        config.get("mcp_servers", {}), config.get("queue_limit", 2),
        config.get("queue_wait", 30), config.get("wakeups"))
    Handler.coordinator = coordinator
    from .wakeups import EventBus
    Handler.events = EventBus()    # wake-ups and tool calls are published on GET /v1/moirai/events
    Handler.approvals = approvals.ApprovalRegistry(Handler.events.publish)
    coordinator.events = Handler.events
    scheduler = None
    if config.get("wakeups"):
        from .wakeups import WakeScheduler
        scheduler = WakeScheduler(coordinator, config["wakeups"], Handler.events)
    Handler.default_model = config.get("default_model") or next(iter(config["models"]))
    Handler.allowed_origins = config.get("allowed_origins")
    Handler.auth_token_env = config.get("auth_token_env")
    host = args.host or config.get("host", "127.0.0.1")
    try:
        validate_host(host, config)
    except ValueError as exc:
        parser.error("invalid host configuration: %s" % exc)
    port = args.port or config.get("port", 8080)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    native = None
    socket_path = args.socket or config.get("socket")
    if socket_path:
        from . import native as native_protocol
        try:
            native = native_protocol.NativeServer(
                native_protocol.default_path() if socket_path == "default" else os.path.expanduser(socket_path),
                coordinator, Handler.events, Handler.approvals, Handler.default_model)
            native.start()
        except (OSError, ValueError) as exc:
            server.server_close()
            coordinator.close()
            parser.error("cannot serve the native protocol: %s" % exc)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise KeyboardInterrupt

    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
        print("moirai: listening on http://%s:%d/v1" % (host, port), file=sys.stderr)
        if native is not None:
            print("moirai: native protocol on %s" % native.path, file=sys.stderr)
        if scheduler is not None:
            scheduler.start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping = True
        try:
            if scheduler is not None:
                scheduler.stop()
            if native is not None:
                native.close()
            try:
                server.server_close()
            finally:
                coordinator.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
