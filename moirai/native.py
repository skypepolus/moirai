"""The gateway's native protocol (NATIVE_PROTOCOL.md) over an AF_UNIX stream socket.

The protocol is length-prefixed JSON frames, one exchange per connection: a request frame, then a reply frame (unary
operations) or typed event frames ending in one terminal frame (`turn`, `events.subscribe`, `approval.request`). It
is the gateway's only interface (server.py); the OpenAI-compatible HTTP layer is the proxy's (proxy.py).
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import queue
import re
import select
import socket
import stat
import struct
import sys
import threading
import time
import traceback

from . import approvals as approvals_module
from . import conversation_api, images, paths
from .chat_templates import CATALOG, QWEN3_5_EFFORT, REPLAY_STYLES, capabilities
from .coordinator import (
    SHUTTING_DOWN, BusyError, ConflictError, ContextLengthError, EngineError, InvalidToolOutputError,
    QueueFullError,
)
from .mcp_orchestration import MAX_RESULT_BYTES
from .ownership import OwnershipError
from .messages import chat_messages, client_tools, reasoning_options

PROTOCOL = 1
MAX_FRAME = 32 * 1024 * 1024
REQUEST_WAIT = float(os.environ.get("MOIRAI_NATIVE_REQUEST_WAIT") or 10.0)    # the variable is a test hook
SOCKET_LIMIT = 103    # bytes of a Unix socket path on macOS
CONVERSATION_ID = re.compile(r"^[0-9A-Fa-f]{16}$")
THINK_END = "</think>"
THINK_MARKER = re.compile(r"^</?think>$")
REASONING_EVENT_BYTES = 2000
REASONING_EVENT_INTERVAL = 0.1


class NativeError(Exception):
    """An error a client is told about: `code` is from the table in NATIVE_PROTOCOL.md, 5."""

    def __init__(self, code, message, **fields):
        super().__init__(message)
        self.code, self.fields = code, fields

    def body(self):
        return dict({"code": self.code, "message": str(self)}, **self.fields)


# ---- frames ----

def _read_exactly(conn, count):
    data = bytearray()
    while len(data) < count:
        chunk = conn.recv(count - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


def read_frame(conn):
    """The next frame's object, None when the peer closed before sending one. Raises NativeError for a bad frame and
    socket.timeout when the peer is too slow."""
    header = _read_exactly(conn, 4)
    if header is None:
        return None
    length = struct.unpack(">I", header)[0]
    if not 0 < length <= MAX_FRAME:
        raise NativeError("invalid_frame", "a frame is from 1 byte to %d MiB" % (MAX_FRAME >> 20))
    body = _read_exactly(conn, length)
    if body is None:
        return None
    try:
        frame = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise NativeError("invalid_frame", "a frame is one UTF-8 JSON object") from None
    if not isinstance(frame, dict):
        raise NativeError("invalid_frame", "a frame is one UTF-8 JSON object")
    return frame


def write_frame(conn, frame):
    body = json.dumps(frame, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(body) > MAX_FRAME:
        raise ValueError("a frame is at most %d MiB" % (MAX_FRAME >> 20))
    conn.sendall(struct.pack(">I", len(body)) + body)


def peer_closed(conn):
    """Whether the client closed its end (it sends nothing after its request, so a readable socket is a closed one)."""
    try:
        if not select.select([conn], [], [], 0)[0]:
            return False
        return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


def peer_uid(conn):
    """The effective user of the process at the other end of a Unix socket, or None where that cannot be told."""
    try:
        if sys.platform == "darwin":
            return struct.unpack_from("II", conn.getsockopt(0, 1, 76))[1]    # LOCAL_PEERCRED: struct xucred
        if sys.platform.startswith("linux"):
            return struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))[1]
    except (OSError, struct.error):
        pass
    return None


def default_path():
    return os.path.join(paths.moirai_path(), "run", "moirai.sock")


# ---- what a turn's reply is made of ----

class Reasoning:
    """Splits the reply of a model whose prompt left its thinking open: that is reasoning up to `</think>`, then the
    answer (without the blank lines between). A model without thinking is all answer."""

    def __init__(self, thinking):
        self.done = not thinking
        self.leading = bool(thinking)
        self.held = ""

    def _answer(self, text):
        if self.leading:
            text = text.lstrip("\n")
            self.leading = not text
        return [("text", text)] if text else []

    def feed(self, text):
        if self.done:
            return self._answer(text)
        self.held += text
        at = self.held.find(THINK_END)
        if at >= 0:
            think, answer = self.held[:at], self.held[at + len(THINK_END):]
            self.held, self.done = "", True
            return ([("reasoning", think)] if think else []) + self._answer(answer)
        # Only a possible marker prefix needs to wait for the next piece.
        cut = self.held.rfind("<")
        if cut < 0 or not THINK_END.startswith(self.held[cut:]):
            cut = len(self.held)
        out, self.held = self.held[:cut], self.held[cut:]
        return [("reasoning", out)] if out else []

    def flush(self):
        text, self.held = self.held, ""
        return [("reasoning", text)] if text and not self.done else []


class Sender:
    """Writes a stream's frames; once the client has gone it drops them, so that the reply is still drained."""

    def __init__(self, conn):
        self.conn = conn
        self.alive = True

    def __call__(self, frame):
        if self.alive:
            try:
                write_frame(self.conn, frame)
            except OSError:
                self.alive = False


# ---- turn requests ----

def _content(content):
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("message content must be a string or an array of parts")
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            parts.append({"type": "text", "text": part.get("text")})
        elif kind == "image":
            parts.append({"type": "image_url", "image_url": {"url": part.get("url")}})
        elif kind == "video":
            parts.append({"type": "video_url", "video_url": {"url": part.get("url")}})
        else:
            raise ValueError("a content part is text, image or video")
    return parts


def _calls(calls):
    if not isinstance(calls, list) or not calls:
        raise ValueError("tool_calls must be a non-empty array")
    result = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
            raise ValueError("each tool call needs a name")
        arguments = call.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must be an object")
        result.append({"id": call.get("id"), "type": "function",
                       "function": {"name": call["name"], "arguments": json.dumps(arguments)}})
    return result


def openai_message(message):
    """A native message in the shape messages.chat_messages reads."""
    if not isinstance(message, dict):
        raise ValueError("each message must be an object")
    role = message.get("role")
    if role not in ("system", "user", "assistant", "tool"):
        raise ValueError("unsupported message role: %s" % role)
    result = {"role": role, "content": _content(message.get("content"))}
    if role == "assistant" and message.get("tool_calls") is not None:
        result["tool_calls"] = _calls(message["tool_calls"])
    if role == "tool":
        result["tool_call_id"] = message.get("call")
    return result


def openai_tools(tools):
    if tools is None:
        return {}
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    wrapped = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("each tool must be an object")
        function = {"name": tool.get("name"), "parameters": tool.get("parameters", {})}
        if "description" in tool:
            function["description"] = tool["description"]
        wrapped.append({"type": "function", "function": function})
    return {"tools": wrapped}


class Turn:
    """A validated `turn` request, in the terms of Coordinator.generate."""

    def __init__(self, server, request):
        coordinator = server.coordinator
        self.expect = request.get("expect_messages")
        conversation = request.get("conversation")
        if conversation is not None and not (
                isinstance(conversation, str) and (conversation == "new" or CONVERSATION_ID.match(conversation))):
            raise NativeError("invalid_request", "conversation must be 'new' or a 16-digit conversation ID",
                              param="conversation")
        managed = conversation is not None
        existing = managed and conversation != "new"
        self.model = request.get("model", server.default_model)
        if not isinstance(self.model, str):
            raise NativeError("invalid_request", "model must be a string", param="model")
        if self.model not in coordinator.models:
            raise NativeError("not_found", "unknown model: " + self.model, param="model")
        if existing and "model" not in request:
            raise NativeError("invalid_request", "a turn of an existing conversation names its model", param="model")
        if self.expect is not None and (type(self.expect) is not int or self.expect < 0 or not existing):
            raise NativeError("invalid_request", "expect_messages is a count, for a turn of an existing conversation",
                              param="expect_messages")
        config = coordinator.models[self.model]
        template = config.get("chat_template", self.model)
        style = CATALOG.get(template, {}).get("style")
        features = capabilities(template)
        history = request.get("history", [])
        if not isinstance(history, list):
            raise NativeError("invalid_request", "history must be an array", param="history")
        if history and existing:
            raise NativeError("invalid_request", "history is for a new conversation or an unmanaged turn", param="history")
        entry = request.get("input")
        if not isinstance(entry, dict):
            raise NativeError("invalid_request", "input must be a message", param="input")
        try:
            tools = client_tools(openai_tools(request.get("tools")))
            wrapped = [openai_message(message) for message in history]
            results = entry.get("role") == "tool_results"
            if results:
                items = entry.get("results")
                if not isinstance(items, list) or not items:
                    raise ValueError("tool_results needs a non-empty array of results")
                for item in items:
                    if not isinstance(item, dict):
                        raise ValueError("each result must be an object")
                    wrapped.append(openai_message({"role": "tool", "call": item.get("call"),
                                                   "content": item.get("content")}))
            elif entry.get("role") == "user":
                wrapped.append(openai_message(entry))
            else:
                raise ValueError("input is a user message or tool_results")
            structured = style in ("qwen3_5", "muse") or (
                bool(tools) and managed and style in ("granite_h", "rwkv"))
            self.messages = chat_messages(wrapped, structured=structured)
            thinking = effort = None
            if features["reasoning_control"]:
                thinking, effort = reasoning_options({"enable_thinking": request.get("thinking"),
                                                      "reasoning_effort": request.get("effort")})
                if not CATALOG[template].get("reasoning_effort", True):
                    effort = None
        except ValueError as error:
            raise NativeError("invalid_request", str(error)) from None
        if results and (conversation == "new" or (existing and (
                not tools or style not in ("qwen3_5", "granite_h", "rwkv", "muse")))):
            # An unmanaged turn may continue a transcript with them, as a plain request does; a managed one only
            # answers the calls its conversation's last reply made.
            raise NativeError("invalid_request",
                              "the results of tool calls belong to a conversation that made the calls, not to a new one"
                              if conversation == "new" else
                              "managed sessions require a model and one new user message "
                              "(or, with the client's tools, the results of the calls the model made)", param="input")
        if tools and not features["client_tools"]:
            raise NativeError("invalid_request", "client-owned tools are not supported by model " + self.model +
                              "; omit tools or choose a tool-capable model",
                              param="tools")
        if not features["vision"] and any(images.names(content) for _, content in self.messages):
            raise NativeError("invalid_request", "model %s does not take pictures or videos" % self.model)
        if managed:
            if not config.get("shutdown"):
                raise NativeError("invalid_request", "managed conversations require a configured shutdown command")
            if conversation == "new" and history:
                if style not in REPLAY_STYLES:
                    raise NativeError("unsupported", "model %s cannot start a conversation from a history" % self.model,
                                      param="history")
                if style != "qwen3_5" and not tools and (config.get("mcp_orchestration") or config.get("history_memory")):
                    raise NativeError("unsupported", "model %s reads only the new message of a conversation when it "
                                      "searches its history or runs MCP tools" % self.model, param="history")
        self.session_id = conversation
        self.tools = tools or None
        self.thinking, self.effort = thinking, effort
        compaction = request.get("compaction", True)
        if type(compaction) is not bool:
            raise NativeError("invalid_request", "compaction must be true or false", param="compaction")
        self.compaction = compaction
        stream_tools_text = request.get("stream_tools_text", False)
        if type(stream_tools_text) is not bool:
            raise NativeError(
                "invalid_request", "stream_tools_text must be true or false",
                param="stream_tools_text")
        self.stream_tools_text = stream_tools_text
        default = CATALOG.get(template, {}).get("thinking", True)
        # DeepSeek R1 always opens reasoning in its prompt. Muse selects a channel in the reply.
        self.reasoning = style == "deepseek" or (style == "qwen3_5" and (default if thinking is None else thinking))
        self.muse_channels = style == "muse"


# ---- the server ----

class NativeServer:
    STREAMING = ("turn", "events.subscribe", "approval.request")

    def __init__(self, path, coordinator, events, approvals, default_model):
        self.path = path
        self.coordinator = coordinator
        self.events = events
        self.approvals = approvals
        self.default_model = default_model
        self._listener = None
        self._lock_fd = None
        self._closing = threading.Event()
        self._thread = None
        self.operations = {
            "hello": self._hello, "models": self._models, "ready": self._ready, "metrics": self._metrics,
            "session.current": self._current, "conversation.list": self._list, "conversation.get": self._get,
            "conversation.title": self._title, "conversation.release": self._release,
            "conversation.suspend": self._suspend, "conversation.compact": self._compact,
            "conversation.fork": self._fork,
            "approval.list": self._approval_list,
            "approval.decide": self._approval_decide,
        }

    # -- the socket --

    def start(self):
        path = os.fspath(self.path)
        if not os.path.isabs(path):
            raise ValueError("the socket path must be absolute")
        if len(os.fsencode(path)) > SOCKET_LIMIT:
            raise ValueError("the socket path %s is longer than the %d bytes a Unix socket may have; use a shorter "
                             "MOIRAI_PATH or socket" % (path, SOCKET_LIMIT))
        directory = os.path.dirname(path)
        try:
            os.makedirs(directory, mode=0o700, exist_ok=True)
        except OSError as error:
            raise ValueError("cannot create %s: %s" % (directory, error)) from None
        info = os.stat(directory)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("%s must be a directory that only its owner can use (mode 0700)" % directory)
        lock = os.open(path + ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(lock)
            raise ValueError("another gateway serves %s" % path) from None
        try:
            if os.path.lexists(path):    # we hold the lock, so what is there is left from a gateway that is gone
                if not stat.S_ISSOCK(os.lstat(path).st_mode):
                    raise ValueError("%s exists and is not a socket" % path)
                os.unlink(path)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            old = os.umask(0o177)
            try:
                listener.bind(path)
            finally:
                os.umask(old)
            os.chmod(path, 0o600)
            listener.listen(16)
        except BaseException:
            os.close(lock)
            raise
        self._lock_fd, self._listener = lock, listener
        self._thread = threading.Thread(target=self._accept, daemon=True, name="moirai-native")
        self._thread.start()

    def close(self):
        self._closing.set()
        listener, self._listener = self._listener, None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
            try:
                os.unlink(self.path)
            except OSError:
                pass
        lock, self._lock_fd = self._lock_fd, None
        if lock is not None:
            os.close(lock)

    def _accept(self):
        while not self._closing.is_set():
            try:
                conn, _ = self._listener.accept()
            except OSError as error:
                if self._closing.is_set() or error.errno in (errno.EBADF, errno.EINVAL):
                    return
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True, name="moirai-native-conn").start()

    # -- one exchange --

    def _serve(self, conn):
        try:
            if peer_uid(conn) != os.getuid():
                return
            conn.settimeout(REQUEST_WAIT)
            try:
                request = read_frame(conn)
            except socket.timeout:
                return self._fail(conn, NativeError("timeout", "no request arrived in %d seconds" % REQUEST_WAIT))
            except NativeError as error:
                return self._fail(conn, error)
            if request is None:
                return
            conn.settimeout(None)
            self._dispatch(conn, request)
        except OSError:
            pass
        except Exception:
            traceback.print_exc(file=sys.stderr)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    @staticmethod
    def _fail(conn, error, stream=False):
        frame = {"event": "error", "error": error.body()} if stream else {"ok": False, "error": error.body()}
        try:
            write_frame(conn, frame)
        except OSError:
            pass

    def _dispatch(self, conn, request):
        operation = request.get("op")
        streaming = operation in self.STREAMING
        try:
            if not isinstance(operation, str):
                raise NativeError("invalid_request", "op must be a string", param="op")
            if operation != "hello" and request.get("v") != PROTOCOL:
                raise NativeError("unsupported_version", "this gateway speaks protocol version %d" % PROTOCOL,
                                  supported=[PROTOCOL])
            if streaming:
                return {"turn": self._turn, "events.subscribe": self._subscribe,
                        "approval.request": self._approval_request}[operation](conn, request)
            handler = self.operations.get(operation)
            if handler is None:
                raise NativeError("unsupported", "unknown operation: %s" % operation, param="op")
            write_frame(conn, dict({"ok": True}, **handler(request)))
        except NativeError as error:
            self._fail(conn, error, streaming)
        except OSError:
            pass
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._fail(conn, NativeError("internal", "the gateway failed"), streaming)

    # -- unary operations --

    def _hello(self, request):
        return {"protocol": [PROTOCOL], "gateway": {"implementation": "python"},
                "features": {"cancel": False, "history_seed": True, "unmanaged_turns": True, "events": self.events is not None,
                             "approvals": self.approvals is not None},
                "limits": {"frame_bytes": MAX_FRAME, "tool_result_bytes": MAX_RESULT_BYTES}}

    def _models(self, request):
        return {"default": self.default_model, "models": [
            {"id": name, "capabilities": capabilities(config.get("chat_template", name))}
            for name, config in self.coordinator.models.items()]}

    def _ready(self, request):
        model = request.get("model")
        if model is not None and model not in self.coordinator.models:
            raise NativeError("not_found", "unknown model: %s" % model, param="model")
        return self.coordinator.readiness(model)

    def _metrics(self, request):
        return {"metrics": self.coordinator.metrics()}

    def _current(self, request):
        return {"session": self.coordinator.current()}

    def _list(self, request):
        limit = conversation_api.clamp_limit(request.get("limit"))
        return {"conversations": conversation_api.listing(
            self.coordinator.ownership_root, limit, self.coordinator.active_conversation())}

    @staticmethod
    def _identifier(request):
        identifier = request.get("id")
        if not isinstance(identifier, str) or not CONVERSATION_ID.match(identifier):
            raise NativeError("invalid_request", "id must be a 16-digit conversation ID", param="id")
        return identifier.upper()

    def _get(self, request):
        found = conversation_api.detail(self.coordinator.ownership_root, self._identifier(request),
                                        self.coordinator.active_conversation())
        if found is None:
            raise NativeError("not_found", "no such conversation", param="id")
        return found

    def _conversation_call(self, action):
        try:
            result = action()
        except OwnershipError as error:
            raise NativeError("conversation_busy", str(error)) from None
        except QueueFullError as error:
            raise NativeError("queue_full", str(error)) from None
        except BusyError as error:
            raise NativeError("conversation_busy", str(error)) from None
        except ValueError as error:
            raise NativeError("invalid_request", str(error)) from None
        except EngineError as error:
            raise NativeError("engine_failed", str(error)) from None
        except OSError as error:
            raise NativeError("internal", str(error)) from None
        return {} if result is None else result

    def _title(self, request):
        identifier, title = self._identifier(request), request.get("title")
        if not isinstance(title, str):
            raise NativeError("invalid_request", "title must be a string", param="title")
        return self._conversation_call(lambda: self.coordinator.set_title(identifier, title))

    def _release(self, request):
        identifier = self._identifier(request)
        return self._conversation_call(lambda: self.coordinator.release(identifier))

    def _suspend(self, request):
        identifier = self._identifier(request)
        return self._conversation_call(lambda: self.coordinator.suspend(identifier))

    def _compact(self, request):
        identifier = self._identifier(request)
        compacted = self._conversation_call(
            lambda: self.coordinator.compact(identifier))
        return {"status": "compacted" if compacted is True else "not_needed"}

    def _fork(self, request):
        identifier = self._identifier(request)
        return self._conversation_call(lambda: self.coordinator.fork(identifier))

    # -- approvals --

    def _registry(self):
        if self.approvals is None:
            raise NativeError("unsupported", "approvals are not available")
        return self.approvals

    @staticmethod
    def _approval_error(error):
        code = {400: "invalid_request", 404: "not_found", 409: "conflict", 429: "queue_full"}.get(error.status, "internal")
        fields = {"approval": error.entry} if error.entry is not None else {}
        return NativeError(code, str(error), **fields)

    def _approval_list(self, request):
        return {"approvals": self._registry().pending()}

    def _approval_decide(self, request):
        try:
            return {"approval": self._registry().decide(request.get("id", ""), request.get("decision"),
                                                         request.get("by", ""))}
        except approvals_module.ApprovalError as error:
            raise self._approval_error(error) from None

    def _approval_request(self, conn, request):
        registry = self._registry()
        try:
            entry = registry.request(request.get("conversation", ""), request.get("tool", ""), request.get("summary", ""),
                                     request.get("detail", ""), request.get("can_suspend", False))
        except approvals_module.ApprovalError as error:
            raise self._approval_error(error) from None
        write_frame(conn, {"event": "pending", "approval": entry})
        key = entry["id"]
        while not self._closing.is_set():
            try:
                entry = registry.get(key, 1.0)
            except approvals_module.ApprovalError as error:
                raise self._approval_error(error) from None
            if entry["state"] != "pending":
                return write_frame(conn, {"event": "decided", "approval": entry})
            if peer_closed(conn):    # the client went away or answered elsewhere: the question is taken back
                try:
                    registry.decide(key, "withdraw", "")
                except approvals_module.ApprovalError:
                    pass
                return
        raise NativeError("shutting_down", SHUTTING_DOWN)

    # -- events --

    def _subscribe(self, conn, request):
        if self.events is None:
            raise NativeError("unsupported", "events are not available")
        wanted = request.get("conversation")
        if wanted is not None and not (isinstance(wanted, str) and CONVERSATION_ID.match(wanted)):
            raise NativeError("invalid_request", "conversation must be a 16-digit conversation ID", param="conversation")
        wanted = wanted.upper() if wanted else None
        subscriber = self.events.subscribe()
        try:
            write_frame(conn, {"event": "subscribed"})
            while not self._closing.is_set():
                try:
                    event = subscriber.get(timeout=1)
                except queue.Empty:
                    if peer_closed(conn):
                        return
                    continue
                if wanted is not None and event.get("conversation") != wanted:
                    continue
                write_frame(conn, dict(event, event="gateway"))
        finally:
            self.events.unsubscribe(subscriber)

    # -- turn --

    def _turn(self, conn, request):
        turn = Turn(self, request)
        send = Sender(conn)
        coordinator = self.coordinator
        started = time.monotonic()
        try:
            with coordinator.admission(lambda: peer_closed(conn)):
                generation = coordinator.generate(
                    turn.model, turn.messages, turn.session_id, turn.tools, _admitted=True, thinking=turn.thinking,
                    effort=turn.effort, expect_messages=turn.expect, allow_compaction=turn.compaction,
                    stream_tool_output=turn.stream_tools_text,
                    progress=lambda fields: send(dict(
                        fields, event="progress",
                        kind=fields.get("kind", "compaction"))))
                try:
                    conversation = None
                    if turn.session_id is not None:
                        conversation = next(generation)[1]
                        send({"event": "started", "conversation": conversation, "model": turn.model})
                    finish = self._relay(generation, turn, send, started, conversation)
                    end = {"event": "end", "finish": finish}
                    if conversation is not None:
                        end.update(conversation=conversation, messages=coordinator.conversation_length())
                    send(end)
                finally:
                    generation.close()
        except Exception as error:
            mapped = self._map(error)
            if mapped is None:
                raise
            send({"event": "error", "error": mapped.body()})
        if not send.alive:
            coordinator.note_disconnect_drained()

    def _relay(self, generation, turn, send, started, conversation):
        split = Reasoning(turn.reasoning)
        muse_reasoning = retry = False
        calls, finish, first = 0, "stop", True
        dashboard_reasoning = ""
        dashboard_reasoning_at = None

        def reasoning_chunk():
            nonlocal dashboard_reasoning, dashboard_reasoning_at
            if not dashboard_reasoning or self.events is None:
                dashboard_reasoning = ""
                return
            text, dashboard_reasoning = dashboard_reasoning, ""
            self.events.publish({"type": "reasoning", "conversation": conversation or "",
                                 "model": turn.model, "text": text})
            dashboard_reasoning_at = time.monotonic()

        def dashboard(chunk):
            nonlocal dashboard_reasoning, dashboard_reasoning_at
            if self.events is None:
                return
            dashboard_reasoning += chunk
            while len(dashboard_reasoning.encode("utf-8")) >= REASONING_EVENT_BYTES:
                total = 0
                cut = 0
                for cut, character in enumerate(dashboard_reasoning, 1):
                    total += len(character.encode("utf-8"))
                    if total > REASONING_EVENT_BYTES:
                        cut -= 1
                        break
                else:
                    cut = len(dashboard_reasoning)
                if cut == 0:
                    cut = 1
                text, dashboard_reasoning = dashboard_reasoning[:cut], dashboard_reasoning[cut:]
                self.events.publish({"type": "reasoning", "conversation": conversation or "",
                                     "model": turn.model, "text": text})
                dashboard_reasoning_at = time.monotonic()
            if dashboard_reasoning and (dashboard_reasoning_at is None or
                                        time.monotonic() - dashboard_reasoning_at >= REASONING_EVENT_INTERVAL):
                reasoning_chunk()

        def pieces(found):
            nonlocal retry
            for channel, text in found:
                frame = {"event": channel, "text": text}
                if channel == "reasoning":
                    dashboard(text)
                    if retry:
                        frame["retry"] = True
                else:
                    reasoning_chunk()
                retry = False
                send(frame)

        for event in generation:
            if first and event[0] not in ("progress", "_retry"):
                self.coordinator.note_first_event(started)
                first = False
            if event[0] == "_preview":
                event = event[1]
            kind = event[0]
            if kind == "_retry":
                pieces(split.flush())
                reasoning_chunk()
                split = Reasoning(turn.reasoning)
                muse_reasoning = False
                retry = True
            elif kind == "_retract_text":
                send({"event": "retract", "channel": "text"})
            elif kind == "control" and THINK_MARKER.fullmatch(event[1]):
                if turn.muse_channels:
                    muse_reasoning = event[1] == "<think>"
                    split.leading = not muse_reasoning
                elif turn.reasoning:
                    if event[1] == THINK_END and not split.done:
                        pieces(split.feed(THINK_END))
                elif turn.thinking is not False:
                    pieces(split.feed(event[1]))
                if event[1] == THINK_END:
                    reasoning_chunk()
            elif kind == "text":
                pieces([("reasoning", event[1])] if muse_reasoning else split.feed(event[1]))
            elif kind == "client_tool_call":
                pieces(split.flush())
                reasoning_chunk()
                function = event[1]["function"]
                send({"event": "tool_call", "index": calls, "id": event[1]["id"], "name": function["name"],
                      "arguments": json.loads(function["arguments"])})
                calls += 1
            elif kind == "warning":
                send({"event": "warning", "message": event[1]})
            elif kind == "progress":
                send(dict(event[1], event="progress"))
            elif kind == "end":
                pieces(split.flush())
                reasoning_chunk()
                if event[1] == "CAN":
                    raise EngineError("the backend failed while generating")
                finish = "length" if event[1] == "ETB" else "tool_calls" if event[1] == "TOOL" else "stop"
        reasoning_chunk()
        return finish

    @staticmethod
    def _map(error):
        if isinstance(error, NativeError):
            return error
        if isinstance(error, ContextLengthError):
            return NativeError("context_length_exceeded",
                               "the prompt does not fit the model's context window: " + str(error))
        if isinstance(error, ConflictError):
            return NativeError("conflict", str(error), messages=error.messages)
        if isinstance(error, OwnershipError):
            return NativeError("conversation_busy", str(error))
        if isinstance(error, QueueFullError):
            return NativeError("queue_full", "generation queue is full", retry_after=1)
        if isinstance(error, BusyError):
            return NativeError("busy", "generation is busy", retry_after=1)
        if isinstance(error, InvalidToolOutputError):
            return NativeError("invalid_tool_output", str(error))
        if isinstance(error, EngineError):
            return NativeError("shutting_down" if str(error) == SHUTTING_DOWN else "engine_failed", str(error))
        if isinstance(error, OSError):
            return NativeError("engine_failed", str(error))
        return None
