"""Runs Moirae sessions and turns user messages into streamed replies."""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import select
import sqlite3
import subprocess
import sys
import threading
import time

from . import images, paths, wire
from .settings import default_system
from .chat_templates import (CATALOG, REPLAY_STYLES, capabilities, continuation_segments,
                             render as render_chat_template, render_segments, tool_response_segments)
from .conversation import Conversation
from .ownership import OwnershipError, SessionOwnership, maintenance_lock
from .processes import ProcessRegistry, global_snapshot
from . import resources

SHUTTING_DOWN = "coordinator is shutting down"
REPLY_IDLE_SECONDS = 10
CLIENT_TOOL_REPAIR_MARKER = "[Moirai tool-format correction]"
CLIENT_TOOL_ROLLBACK_STYLES = ("qwen3_5", "muse")
COMPACTION_REASONING_EVENT_BYTES = 2000
COMPACTION_REASONING_EVENT_INTERVAL = 0.1


def _client_tool_repair(reason, style):
    prefix = (
        CLIENT_TOOL_REPAIR_MARKER + "\n"
        "The previous client tool call was rejected: " + str(reason) + "\n"
    )
    if "exceeds size limit" in str(reason):
        return prefix + (
            "This is gateway validation, not tool output. "
            "The reply's combined tool-call body is larger than the gateway's 16 KiB limit. "
            "Do not repeat the same payload. Emit one call with a smaller chunk, wait for its result, "
            "then continue in later tool rounds. For a new file, start with a small chunk ending in a "
            "unique continuation marker; in later calls replace only that marker with the next chunk plus "
            "the same marker, and replace it with the final chunk to finish. Do not mention or reproduce "
            "this notice."
        )
    prefix += (
        "Retry the original request now. Use the exact listed format and close every marker; "
        "do not put text after the closing call marker.\n"
    )
    if style == "qwen3_5":
        return prefix + (
            "<tool_call>\n"
            "<function=TOOL_NAME>\n"
            "<parameter=ARG_NAME>\n"
            "VALUE\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
    if style == "muse":
        return prefix + (
            "<atem:function_calls>\n"
            '<atem:invoke name="TOOL_NAME">\n'
            '<atem:parameter name="ARG_NAME">VALUE</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
    return prefix + (
        "<tool_call>\n"
        '{"name":"TOOL_NAME","arguments":{"ARG_NAME":"VALUE"}}\n'
        "</tool_call>"
    )


def _canonical_json(value):
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        escaped = []
        escapes = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
        for char in value:
            escaped.append(escapes.get(char, "\\u%04x" % ord(char) if ord(char) < 0x20 else char))
        return '"' + "".join(escaped) + '"'
    if isinstance(value, int):
        return "%.0f" % float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("out of range float values are not JSON")
        text = "%.15g" % value
        return text + ".0" if not any(marker in text for marker in ".eE") else text
    if isinstance(value, list):
        return "[" + ",".join(_canonical_json(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(
            _canonical_json(key) + ":" + _canonical_json(value[key]) for key in sorted(value)) + "}"
    raise TypeError("not a JSON value: %s" % type(value).__name__)


class EngineError(RuntimeError):
    pass


class ReplyTimeoutError(EngineError):
    """An accepted prompt stopped making progress."""


class InvalidToolOutputError(EngineError):
    """The model produced a client-tool request that cannot be delivered safely."""


class ContextLengthError(EngineError):
    """The input frontend refused the prompt because it does not fit the model."""


# What the input frontends print on standard error when a prompt does not fit.
PROMPT_TOO_LONG = ("Prompt exceeds", "Prompt is too long", "it is too long")


class ConflictError(RuntimeError):
    """A turn expected a conversation of another length than it has (`messages`, its canonical messages)."""

    def __init__(self, messages, expected):
        super().__init__("the conversation has %d message(s), not the %d the request expected" % (messages, expected))
        self.messages = messages


class BusyError(EngineError):
    pass


class QueueFullError(BusyError):
    pass


class QueueTimeoutError(BusyError):
    pass


# The engine marks a session whose context or history is full in its metadata (PROTOCOL.md).
_META_MAGIC, _META_VERSION, _META_STATUS = b"MOIRAE01", 4, 52
_META_FILE = "context.meta"
_META_START_OFFSET, _META_END_OFFSET = 24, 32
_META_CONTEXT_LIMIT = 48
_STATUS_FULL = (4, 5)  # context full, history full


def _session_is_full(session_root, session_id):
    """Whether the engine marked this session full, so the next prompt would be refused."""
    if not isinstance(session_id, str):
        return False
    path = os.path.join(os.path.expanduser(session_root), session_id, _META_FILE)
    try:
        with open(path, "rb") as source:
            meta = source.read(_META_STATUS + 4)
    except OSError:
        return False
    return (len(meta) == _META_STATUS + 4 and meta[:8] == _META_MAGIC
            and int.from_bytes(meta[8:12], "little") == _META_VERSION
            and int.from_bytes(meta[_META_STATUS:_META_STATUS + 4], "little") in _STATUS_FULL)


def _session_context_limit(session_root, session_id):
    """The context limit the engine wrote into the session's metadata, or None."""
    if not isinstance(session_id, str):
        return None
    path = os.path.join(os.path.expanduser(session_root), session_id, _META_FILE)
    try:
        with open(path, "rb") as source:
            meta = source.read(_META_CONTEXT_LIMIT + 4)
    except OSError:
        return None
    if (len(meta) != _META_CONTEXT_LIMIT + 4 or meta[:8] != _META_MAGIC
            or int.from_bytes(meta[8:12], "little") != _META_VERSION):
        return None
    return int.from_bytes(meta[_META_CONTEXT_LIMIT:_META_CONTEXT_LIMIT + 4], "little") or None


def _session_usage(session_root, session_id):
    """The completed session's (used tokens, context limit), or (None, None)."""
    if not isinstance(session_id, str):
        return None, None
    path = os.path.join(os.path.expanduser(session_root), session_id, _META_FILE)
    try:
        with open(path, "rb") as source:
            meta = source.read(_META_STATUS + 4)
    except OSError:
        return None, None
    if (len(meta) != _META_STATUS + 4 or meta[:8] != _META_MAGIC
            or int.from_bytes(meta[8:12], "little") != _META_VERSION):
        return None, None
    start = int.from_bytes(meta[_META_START_OFFSET:_META_START_OFFSET + 8], "little")
    end = int.from_bytes(meta[_META_END_OFFSET:_META_END_OFFSET + 8], "little")
    limit = int.from_bytes(meta[_META_CONTEXT_LIMIT:_META_CONTEXT_LIMIT + 4], "little")
    return (end - start if end >= start else None), (limit or None)


def _session_history_end(session_root, session_id):
    """The session's current end offset, or None when the engine cannot expose a rollback boundary."""
    if not isinstance(session_id, str):
        return None
    path = os.path.join(os.path.expanduser(session_root), session_id, _META_FILE)
    try:
        with open(path, "rb") as source:
            meta = source.read(_META_END_OFFSET + 8)
    except OSError:
        return None
    if (len(meta) != _META_END_OFFSET + 8 or meta[:8] != _META_MAGIC
            or int.from_bytes(meta[8:12], "little") != _META_VERSION):
        return None
    return int.from_bytes(meta[_META_END_OFFSET:_META_END_OFFSET + 8], "little")


def _discard_engine_session(session_root, session_id):
    from .maintenance import discard_engine_session
    return discard_engine_session(session_root, session_id)


def _format_messages(model, messages):
    rendered = render_chat_template(model, messages)
    if rendered is not None:
        return rendered
    if len(messages) == 1 and messages[0][0] == "user":
        return messages[0][1]
    transcript = "\n\n".join("[%s]\n%s" % (role.upper(), content)
                             for role, content in messages)
    return ("Conversation transcript. Interpret the role labels and respond to the final "
            "user message.\n\n" + transcript)


def _frame_prompt(template, messages, reuse, preface="", thinking=None, effort=None):
    """The prompt for the engine. `preface` is text put before the new user message of a live session."""
    if reuse:
        segments = continuation_segments(template, preface + messages[-1][1], thinking, effort)
        if segments is not None:
            return wire.encode_segments(segments), True
        return wire.encode_message(preface + messages[-1][1]), False
    segments = render_segments(template, messages, thinking, effort)
    if segments is not None:
        return wire.encode_segments(segments), True
    return wire.encode_message(_format_messages(template, messages)), False


def _expand(cmd):
    if isinstance(cmd, str):
        cmd = [cmd]
    return [os.path.expanduser(part) for part in cmd]


def _reap_legacy(process, timeout):
    if process is None:
        return True
    try:
        return process.wait(timeout=timeout) == 0
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return False


def _resume_directory(session_root, session_id):
    if not re.fullmatch(r"[0-9A-Fa-f]{16}", session_id):
        raise EngineError("session ID must contain 16 hexadecimal digits")
    directory = os.path.join(os.path.expanduser(session_root), session_id.upper())
    if not os.path.isdir(directory):
        raise EngineError("session directory does not exist: " + directory)
    if any(os.path.lexists(os.path.join(directory, name))
           for name in ("backend.sock", "output.sock")):
        raise EngineError("session has active or stale sockets; stop and inspect it first")
    return directory


class Session:
    suspended = False  # its engine was stopped to free memory while the conversation stays open
    _reply_timed_out = False
    awaiting_results = False  # its last reply called the client's tools, whose results have not come
    last_call_id = None  # the ID of the call the model made last (Granite-H and RWKV-7 read it in the result)
    repaired = False  # this engine session also holds a prompt-only correction and cannot represent the canonical link
    _suspended_clean = None

    def __init__(self, model, cfg, session_root, ready_timeout, session_id=None,
                 ownership_root=None, conversation_id=None):
        ownership_root = ownership_root or paths.ownership_session_root()
        self.model = model
        self.cfg = cfg
        self.session_root = session_root
        self.messages = []
        self.output = None
        self.backend = None
        self.ownership = None
        self.healthy = False
        self.turns = 0
        self.effort = None  # the reasoning effort the conversation's first prompt asked for
        self.thinking = None  # whether the latest turn asked the model to think (None: not a choice)
        self.tools_key = None  # the client's tools, which the first prompt of a Qwen3.8 session listed
        self.managed = False
        self.processes = ProcessRegistry()
        self.maintenance_fd = maintenance_lock(ownership_root)
        self.id = None
        self.directory = None  # the engine session's directory under the session root
        activated = False
        try:
            if session_id is not None:
                self.id = session_id.upper()
            else:
                out = subprocess.run(_expand(cfg["session_create"]), capture_output=True, text=True)
                self.id = out.stdout.strip()
                if out.returncode != 0 or not self.id:
                    raise EngineError("session_create failed: " + out.stderr.strip())
            self.ownership = SessionOwnership(ownership_root, self.id, model, cfg, session_root,
                                              new=session_id is None,
                                              conversation_id=conversation_id)
            self.turns = self.ownership.record["turns"]
            directory = (_resume_directory(session_root, self.id) if session_id is not None else
                         os.path.join(os.path.expanduser(session_root), self.id))
            self.ownership.save("active", self.turns)
            activated = True
            self.directory = directory
            self.processes.set_label("session:%s" % self.id)
            self._start(directory, ready_timeout)
            self.healthy = True
        except BaseException:
            try:
                if activated and session_id is None:
                    self.close()
                elif activated:
                    self._abort_start()
            finally:
                try:
                    if self.ownership is not None:
                        self.ownership.close()
                finally:
                    self.ownership = None
                    if self.maintenance_fd is not None:
                        os.close(self.maintenance_fd)
                        self.maintenance_fd = None
            if activated and session_id is None:
                # No conversation links a session that never started.
                _discard_engine_session(session_root, self.id)
            raise

    def _abort_start(self):
        for proc in (self.backend, self.output):
            self.processes.reap(proc, 0.1)
        if self.output is not None and self.output.stdout:
            self.output.stdout.close()

    def _start(self, directory, ready_timeout):
        sid = ["--session-id", self.id]
        self.output = self.processes.register("output_frontend", subprocess.Popen(
            _expand(self.cfg["output_frontend"]) + sid + ["--stream", "--no-color"],
            stdout=subprocess.PIPE))
        self.backend = self.processes.register(
            "backend", subprocess.Popen(_expand(self.cfg["backend"]) + sid))
        parser = wire.ReplyParser()
        deadline = time.monotonic() + ready_timeout
        ready = False
        while not (ready and os.path.exists(os.path.join(directory, "backend.sock"))):
            if self.backend.poll() is not None or self.output.poll() is not None:
                raise EngineError("a Moirae process exited during start-up")
            if time.monotonic() > deadline:
                raise EngineError("session start-up timed out")
            if not ready:
                if select.select([self.output.stdout], [], [], 0.2)[0]:
                    data = os.read(self.output.stdout.fileno(), 4096)
                    ready = any(e[0] == "ready" for e in parser.feed(data))
            else:
                time.sleep(0.1)

    def send(self, message, raw=False, rollback_checkpoint=False, replay=False):
        self.rendered_replay = replay
        if raw:
            for name in wire.image_names(message):
                try:
                    images.stage(self.directory, name)
                except images.ImageError as exc:
                    raise EngineError(str(exc)) from exc
        was_healthy, self.healthy = self.healthy, False
        self.turn_start = (_session_history_end(self.session_root, self.id)
                           if rollback_checkpoint else None)
        self.turns_before = self.turns
        args = _expand(self.cfg["input_frontend"]) + ["--session-id", self.id]
        if raw:
            args.append("--raw")
        if rollback_checkpoint:
            args.append("--rollback-checkpoint")
        for _ in range(200):
            run = subprocess.run(args, input=message, capture_output=True)
            reply = run.stdout[:1]
            if reply == bytes([wire.ACK]):
                return
            if reply == bytes([wire.NAK]):
                time.sleep(0.05)
                continue
            detail = run.stderr.decode("utf-8", "replace").strip()
            if rollback_checkpoint and "Usage:" in detail:
                rollback_checkpoint = False
                args.remove("--rollback-checkpoint")
                self.turn_start = None
                continue
            if any(marker in detail for marker in PROMPT_TOO_LONG):
                self.healthy = was_healthy  # the engine took none of the prompt
                raise ContextLengthError("prompt rejected: " + detail)
            raise EngineError("prompt rejected: " + detail)
        raise EngineError("session stayed busy")

    def rollback(self):
        """Restores the in-process pre-prompt checkpoint; false with no compatible backend checkpoint."""
        target = getattr(self, "turn_start", None)
        shutdown = self.cfg.get("shutdown")
        if target is None or not shutdown:
            return False
        try:
            run = subprocess.run(
                _expand(shutdown) + ["--session-id", self.id, "--rollback-to", str(target)],
                capture_output=True, timeout=40)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if run.returncode != 0:
            return False
        self.healthy = True
        self.turn_start = None
        self.turns = self.turns_before
        return True

    def events(self, reply_timeout):
        parser = wire.ReplyParser()
        fd = self.output.stdout.fileno()
        current = total = 0
        deadline = time.monotonic() + reply_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                self._reply_timed_out = True
                raise ReplyTimeoutError("timed out waiting for the reply: no progress for %g seconds" % reply_timeout)
            data = os.read(fd, 4096)
            if not data:
                raise EngineError("output frontend stopped before the reply ended")
            for event in parser.feed(data):
                if event[0] in ("progress", "prefill"):
                    if total and (event[2] != total or event[1] <= current):
                        continue
                    current, total = event[1:]
                    if current:
                        deadline = time.monotonic() + reply_timeout
                    replay = event[0] == "progress" or self.rendered_replay
                    yield ("progress", {
                        "kind": "replay" if replay else "prefill",
                        "phase": "replaying" if replay else "prefilling",
                        "current": current, "total": total,
                    })
                elif event[0] in ("text", "control"):
                    if event[1]:
                        deadline = time.monotonic() + reply_timeout
                    yield event
                elif event[0] == "protocol_error":
                    raise EngineError(event[1])
                elif event[0] == "end":
                    if event[1] != "CAN":
                        self.healthy = True
                        self.turns += 1
                    yield event
                    return

    def suspend(self):
        """Stops the engine and keeps the object as a marker of the open conversation; a new Session resumes it."""
        clean = self.close()
        self.suspended, self._suspended_clean = True, clean
        return clean

    def close(self):
        if self.suspended:
            return self._suspended_clean
        try:
            return self._close()
        finally:
            try:
                if self.ownership is not None:
                    self.ownership.close()
            finally:
                self.ownership = None
                if self.maintenance_fd is not None:
                    os.close(self.maintenance_fd)
                    self.maintenance_fd = None

    def _close(self):
        shutdown = self.cfg.get("shutdown")
        clean = not self._reply_timed_out and self._shutdown() and self.healthy
        processes = getattr(self, "processes", None)
        timeout = 30 if shutdown else 0.1
        for proc in (self.backend, self.output):
            if self._reply_timed_out and processes is not None:
                reaped = processes.reap(proc, 0, terminate_timeout=0.2)
            else:
                reaped = (processes.reap(proc, timeout) if processes is not None
                          else _reap_legacy(proc, timeout))
            if not reaped:
                clean = False
        if self.output is not None and self.output.stdout:
            self.output.stdout.close()
        if clean and self.ownership is not None:
            self.ownership.save("clean", self.turns)
        return clean

    def _shutdown(self):
        shutdown = self.cfg.get("shutdown")
        if not shutdown or not self.id:
            return False
        try:
            # Qwen shutdown allows up to 600 seconds for each of two sockets.
            result = subprocess.run(_expand(shutdown) + ["--session-id", self.id],
                                    capture_output=True, timeout=1210)
            if result.returncode:
                print("moirai: session shutdown failed (exit %d): %s" %
                      (result.returncode, result.stderr.decode("utf-8", "replace").strip()),
                      file=sys.stderr)
                return False
            return True
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("moirai: session shutdown failed: %s" % exc, file=sys.stderr)
            return False


class Coordinator:
    """Keeps one live session and reuses it while a conversation continues.

    The engine holds its prompt and reply history. An exact transcript extension
    sends only its new user message; a changed or restarted transcript starts a
    new session with the role-labeled history serialized as user text.
    """

    def __init__(self, models, session_root=None, ready_timeout=900,
                 reply_timeout=REPLY_IDLE_SECONDS, ownership_root=None, mcp_servers=None,
                 queue_limit=2, queue_wait=30, wakeups=None):
        for model, config in models.items():
            if "chat_template" in config:
                template = config["chat_template"]
                if not isinstance(template, str) or template not in CATALOG:
                    raise ValueError("invalid chat_template for model %s: %r" % (model, template))
            if "history_memory" in config:
                from .history_memory import validate_config
                validate_config(config["history_memory"], config.get("chat_template", model))
            if "compaction" in config:
                from .compaction import validate_config
                validate_config(config["compaction"], config.get("chat_template", model))
            if "transfer" in config:
                from .compaction import validate_config
                if "compaction" in config:
                    raise ValueError("model %s has compaction, which already covers a transfer" % model)
                validate_config(config["transfer"], config.get("chat_template", model), transfer=True)
            if "pressure_suspend" in config:
                from .pressure import validate_config
                validate_config(config["pressure_suspend"])
            if "mcp_orchestration" in config:
                from .mcp_orchestration import validate_config
                validate_config(config["mcp_orchestration"],
                                config.get("chat_template", model), mcp_servers or {})
        self.models = models
        self.session_root = session_root or paths.engine_session_root()
        self.ready_timeout = ready_timeout
        self.reply_timeout = min(reply_timeout, REPLY_IDLE_SECONDS)
        self.ownership_root = ownership_root or paths.ownership_session_root()
        self.mcp_servers = mcp_servers or {}
        self.wakeups = wakeups  # the validated `wakeups` section (wakeups.validate_config), or None
        self._wake_turn = False  # a wake-up's turn is running: its tool calls may not arm another
        self.events = None  # the EventBus of GET /v1/moirai/events, set by the server
        self._progress = None    # what a generation was given to tell its client how a compaction goes
        self._compaction = {}    # the compaction under way: its mode, part, parts and start
        self._tool_calls = itertools.count(1)
        self._lock = threading.Lock()
        self._admission = threading.Condition()
        self._queue_limit = queue_limit
        self._queue_wait = queue_wait
        self._queue = []
        self._closing = threading.Event()
        self._metrics_lock = threading.Lock()
        self._metrics = {
            "generations_started": 0,
            "active_generations": 0,
            "busy_rejections": 0,
            "queue_rejections": 0,
            "queue_timeouts": 0,
            "queue_cancelled": 0,
            "queued_requests": 0,
            "disconnects_drained": 0,
            "generation_seconds_total": 0.0,
            "generation_seconds_max": 0.0,
            "first_event_seconds_total": 0.0,
            "first_event_seconds_max": 0.0,
            "first_events": 0,
            "model_input_bytes_total": 0,
            "model_input_bytes_max": 0,
            "engine_sessions_started": 0,
            "mcp_tool_calls": 0,
            "mcp_tool_seconds_total": 0.0,
            "mcp_tool_seconds_max": 0.0,
        }
        self._session = None
        self._conversation = None
        self._idle = None  # the Event that stops the watcher of a conversation that waits for the client's tool results
        self._rolling = None
        self._orchestration_tools = set()

    @contextlib.contextmanager
    def admission(self, cancelled=None, immediate=False):
        """Holds the generation lock; `immediate` refuses at once instead of queueing behind another request."""
        token = object()
        deadline = time.monotonic() + self._queue_wait
        with self._admission:
            if not self._lock.acquire(blocking=False):
                if immediate:
                    raise QueueFullError("generation is busy")
                if self._queue_limit == 0 or len(self._queue) >= self._queue_limit:
                    self._note_cancel("queue_rejections")
                    with self._metrics_lock:
                        self._metrics["busy_rejections"] += 1
                    raise QueueFullError("generation queue is full")
                self._queue.append(token)
                with self._metrics_lock:
                    self._metrics["queued_requests"] = len(self._queue)
                self._wait_for_admission(token, deadline, cancelled)
        started = time.monotonic()
        accepted = False
        try:
            if self._closing.is_set():
                raise EngineError(SHUTTING_DOWN)
            with self._metrics_lock:
                self._metrics["generations_started"] += 1
                self._metrics["active_generations"] = 1
                accepted = True
            yield
        finally:
            self._lock.release()
            with self._admission:
                self._admission.notify_all()
            if accepted:
                elapsed = time.monotonic() - started
                with self._metrics_lock:
                    self._metrics["active_generations"] = 0
                    self._metrics["generation_seconds_total"] += elapsed
                    self._metrics["generation_seconds_max"] = max(
                        self._metrics["generation_seconds_max"], elapsed)

    def _wait_for_admission(self, token, deadline, cancelled):
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._note_cancel("queue_timeouts")
                    raise QueueTimeoutError("generation queue wait expired")
                if self._closing.is_set():
                    self._note_cancel("queue_cancelled")
                    raise BusyError(SHUTTING_DOWN)
                if cancelled is not None and cancelled():
                    self._note_cancel("queue_cancelled")
                    raise BusyError("request was cancelled while queued")
                if self._queue[0] is token and self._lock.acquire(blocking=False):
                    return
                self._admission.wait(min(remaining, 0.1))
        finally:
            self._queue.remove(token)
            with self._metrics_lock:
                self._metrics["queued_requests"] = len(self._queue)
            self._admission.notify_all()

    def _note_cancel(self, name):
        with self._metrics_lock:
            self._metrics[name] += 1

    def note_disconnect_drained(self):
        with self._metrics_lock:
            self._metrics["disconnects_drained"] += 1

    def metrics(self):
        with self._metrics_lock:
            return dict(self._metrics)

    def note_metric(self, name, amount=1):
        with self._metrics_lock:
            self._metrics[name] += amount

    def note_metric_bytes(self, label, size):
        with self._metrics_lock:
            self._metrics[label + "_bytes_total"] += size
            self._metrics[label + "_bytes_max"] = max(
                self._metrics[label + "_bytes_max"], size)

    def note_first_event(self, started):
        elapsed = max(0.0, time.monotonic() - started)
        with self._metrics_lock:
            self._metrics["first_events"] += 1
            self._metrics["first_event_seconds_total"] += elapsed
            self._metrics["first_event_seconds_max"] = max(
                self._metrics["first_event_seconds_max"], elapsed)

    def note_mcp_tool_call(self, started):
        elapsed = max(0.0, time.monotonic() - started)
        with self._metrics_lock:
            self._metrics["mcp_tool_calls"] += 1
            self._metrics["mcp_tool_seconds_total"] += elapsed
            self._metrics["mcp_tool_seconds_max"] = max(
                self._metrics["mcp_tool_seconds_max"], elapsed)

    def generate(self, model, messages, session_id=None, client_tools=None, _admitted=False,
                 thinking=None, effort=None, progress=None, expect_messages=None,
                 allow_compaction=True, _repair_reason=None, _announce_session=True,
                 stream_tool_output=False):
        """Yields ("text", s) / ("control", name) events, then ("end", reason).

        `thinking` (a bool) and `effort` ("xhigh", "medium" or "low") are per-request choices for a model
        whose template has them (capabilities()["reasoning_control"]); other models ignore them. The effort
        is part of the system turn that opens a conversation, so a live session of another effort is
        started over, and a managed conversation keeps the effort of its first turn.

        `progress(fields)` is called as a compaction goes on (see _note_progress); every generation also publishes
        the same fields as `compaction_progress` events. `expect_messages` (a managed conversation's ID in `session_id`)
        refuses the turn with ConflictError, before anything starts, unless the conversation holds that many canonical
        messages (see conversation_length).
        """
        if model not in self.models:
            raise EngineError("unknown model: " + model)
        if not messages or messages[-1][0] not in ("user", "tool"):
            raise EngineError("no user message")
        memory = self.models[model].get("history_memory")
        orchestration = self.models[model].get("mcp_orchestration")
        if client_tools:
            orchestration = memory = None  # the client's tools are the ones the model is given
        if memory is not None and session_id is None:
            if self._style(model) != "qwen3_5":
                raise EngineError("history memory requires a managed conversation")
            memory = None   # a Qwen3.8 request that is not a managed conversation has no history of ours to search
        if orchestration is not None and session_id is None:
            raise EngineError("MCP orchestration requires a managed conversation")
        compaction = self.models[model].get("compaction")
        transfer = self.models[model].get("transfer")
        if not allow_compaction:
            compaction = transfer = None
        if compaction is not None and compaction.get("managed_only") and session_id is None:
            compaction = None   # a default for managed conversations; other requests are left as they are
        if (compaction is not None or transfer is not None) and session_id is None:
            raise EngineError("compaction requires a managed conversation")
        if client_tools and not capabilities(
                self.models[model].get("chat_template", model))["client_tools"]:
            raise EngineError("client-owned tools require a tool-capable model")
        if not capabilities(self.models[model].get("chat_template", model))["reasoning_control"]:
            thinking = effort = None
        if not capabilities(self.models[model].get("chat_template", model))["vision"] and any(
                images.names(content) for _, content in messages):
            raise EngineError("model %s cannot take pictures" % model)
        context = contextlib.nullcontext() if _admitted else self.admission()
        with context:
            if expect_messages is not None:
                count = self._stored_length(session_id)
                if count != expect_messages:
                    raise ConflictError(count, expect_messages)
            self._progress = progress
            self._stop_idle_watch()
            pending_results = bool(session_id is not None and messages[-1][0] == "tool")
            if self._session is not None:
                self._session.awaiting_results = False
            tools_key = self._tools_key(model, client_tools, session_id is not None)
            session, reuse = self._select_session(model, messages, session_id, effort, tools_key)
            if not reuse:
                self.note_metric("engine_sessions_started", 1)
            conversation = self._conversation
            if session_id is not None and messages[-1][0] == "tool":
                try:
                    self._check_results(conversation, messages)
                except OwnershipError:
                    self._wait_again_for_results(conversation)    # the request changed nothing
                    raise
            if session_id is not None and _announce_session:
                yield ("session", conversation.id)
            template = self.models[model].get("chat_template", model)
            canonical_messages = self._canonical_messages(template, messages, reuse, session_id)
            prompt_messages = canonical_messages if session_id is not None else messages
            preface = ""
            prompt_messages, reuse, summary, compacted = self._maybe_compact(
                model, template, prompt_messages, reuse, compaction or transfer,
                keep_live=compaction is None, client_tools=client_tools,
                pending_results=pending_results)
            if compacted:
                session = self._session
                self._note_progress("reading")
                yield ("warning", "conversation context compacted; canonical history "
                                 "remains unchanged")
            if (reuse and session_id is not None and (compaction or transfer) is not None and memory is None
                    and orchestration is None):
                preface = self._live_excerpts(
                    model, compaction or transfer, canonical_messages, client_tools is not None)
            tool_catalog = None
            if orchestration is not None and not reuse:
                from . import mcp_orchestration
                _, tool_catalog = mcp_orchestration.discover(
                    orchestration, self.mcp_servers)
                self._orchestration_tools = {tool["name"] for tool in tool_catalog}
            if memory is not None and not reuse and client_tools is None and self._style(model) == "qwen3_5":
                from . import history_memory
                tool_catalog = (tool_catalog or []) + [history_memory.qwen_tool()]
            prompt_user = messages[-1][1]
            if _repair_reason is not None:
                correction = _client_tool_repair(_repair_reason, CATALOG.get(template, {}).get("style"))
                prompt_messages = list(prompt_messages) + [("user", correction)]
                prompt_user += "\n\n" + correction
                session.repaired = True
            message, raw_template = self._turn_prompt(
                template, prompt_messages, prompt_user, reuse, memory, summary,
                tool_catalog, client_tools, preface, thinking, effort, session_id is not None)
            if not reuse:
                session.effort = effort
                session.tools_key = tools_key
            session.thinking = thinking
            input_bytes = len(message)
            self.note_metric_bytes("model_input", input_bytes)
            turn = self._run_turn(session, conversation, template, messages,
                                  canonical_messages, message, raw_template, reuse,
                                  session_id is not None, memory, orchestration,
                                  client_tools, compaction, stream_tool_output)
            terminal = None
            repair = None
            try:
                for event in turn:
                    if event[0] == "end":
                        terminal = event
                        continue
                    if self._compaction and event[0] != "progress":
                        self._note_progress("done")
                        self._compaction = {}
                    yield event
                if terminal is not None and terminal[1] != "CAN" and session_id is not None:
                    if summary is not None:
                        self._commit_rolling_engine(session)
                    self._publish_context_usage(model)
                    checkpoint = self._checkpoint_after_turn(model, compaction)
                    if checkpoint == "saved":
                        yield ("warning", "conversation context compacted; canonical history remains unchanged")
                    elif checkpoint not in (None, "not_needed"):
                        yield ("warning", checkpoint)
                    if checkpoint != "not_needed":
                        self._publish_context_usage(model)
                if terminal is not None:
                    yield terminal
            except InvalidToolOutputError as error:
                if client_tools is None:
                    raise
                reason = str(error)
                if _repair_reason is None:
                    if (self._style(model) in CLIENT_TOOL_ROLLBACK_STYLES
                            and session.rollback()):
                        repair = (conversation.id if session_id is not None else None, reason)
                    else:
                        if os.environ.get("MOIRAI_DEBUG_RESUME"):
                            print("moirai: client-tool repair has no usable checkpoint; "
                                  "rendering the canonical history", file=sys.stderr)
                        self._reject_client_turn(conversation, session)
                        repair = (conversation.id if session_id is not None else None, reason)
                else:
                    self._reject_client_turn(conversation, session)
                    raise
            finally:
                getattr(turn, "close", lambda: None)()
                if compacted:
                    self._compaction = {}
            if repair is not None:
                repair_session, reason = repair
                yield ("_retry", None)
                yield from self.generate(
                    model, messages, repair_session, client_tools, _admitted=True,
                    thinking=thinking, effort=effort, progress=progress,
                    allow_compaction=allow_compaction, _repair_reason=reason,
                    _announce_session=False, stream_tool_output=stream_tool_output)

    def _maybe_compact(self, model, template, prompt_messages, reuse, config, keep_live=False,
                       client_tools=None, pending_results=False):
        """Applies the conversation's summary and, when the result outgrows the budget, refreshes it.

        The summary covers the first `covers` canonical messages. Later turns send it with the
        messages after it, so the model is asked to summarize again only when that prompt no
        longer fits, and then only for what the summary does not cover yet.
        """
        if config is None or (keep_live and reuse):
            # A model that keeps its own state (`transfer`) is never compacted while its session lives.
            return prompt_messages, reuse, None, False
        from . import compaction
        limit = _session_context_limit(self.session_root, self._session.id) if self._session else None
        if (pending_results and reuse and client_tools is not None
                and self._session is not None and not self._session.repaired
                and config.get("summary_in_session")
                and CATALOG.get(template, {}).get("style") == "qwen3_5"):
            used, actual_limit = _session_usage(self.session_root, self._session.id)
            if used is not None:
                tail = self._tail(prompt_messages)
                response = wire.encode_segments(tool_response_segments(
                    template, [content for _, content in prompt_messages[-tail:]],
                    self._session.thinking))
                try:
                    incoming = compaction.wire_tokens(config, response)
                except (ValueError, RuntimeError):
                    incoming = None
                if incoming is not None and compaction.pending_tool_room(
                        config, used, actual_limit, incoming):
                    return prompt_messages, True, None, False
        state = self._rolling_summary(prompt_messages)
        if (state is not None and not reuse and self._conversation.made_for_other_model(
                state["engine"], model, self.models[model], self.session_root)
                and not compaction.needed(config, template, prompt_messages, limit)):
            # The summary was made for another model (this is a switch). The whole conversation fits
            # here, so replay it as it was said; the summary stays for when it stops fitting.
            return prompt_messages, reuse, None, False
        raw = prompt_messages[state["covers"]:] if state else prompt_messages
        effective = compaction.compacted_messages(state["summary"], raw) if state else raw
        # A reply cut off by the end of the context leaves the session full; the estimate need not see it
        # (tool prompts, for one, take room it does not count). Compact then, if there is anything to.
        full = (reuse and self._session is not None and compaction.split(config, raw)[0] != []
                and _session_is_full(self.session_root, self._session.id))
        if not full and not compaction.needed(config, template, effective, limit):
            if state is None:
                return prompt_messages, reuse, None, False
            if reuse:
                return effective, True, state["summary"], False
            # A fresh engine session is seeded from the summary, so give it the exact messages the
            # summary replaced that bear on the question too.
            excerpts = self._excerpts(model, config, prompt_messages[:state["covers"]], prompt_messages[-1][1],
                                      client_tools is not None)
            return (compaction.compacted_messages(state["summary"], raw, excerpts), False,
                    state["summary"], False)
        old, recent = compaction.split(config, raw)
        if not old:
            raise EngineError("conversation cannot be compacted while preserving recent messages")
        live = (reuse and not full and not pending_results and self._session is not None
                and CATALOG.get(template, {}).get("style") == "qwen3_5")
        summary = self._compact(model, old, config, state["summary"] if state else None, limit, live)
        covers = (state["covers"] if state else 0) + len(old)
        self._rolling = {"conversation": self._conversation.id, "covers": covers,
                         "digest": compaction.digest(prompt_messages[:covers]),
                         "summary": summary, "engine": self._session.id}
        try:
            compaction.save_state(self._conversation.directory, self._rolling)
        except (OSError, ValueError) as exc:
            print("moirai: could not save the compaction summary: %s" % exc, file=sys.stderr)
        excerpts = self._excerpts(model, config, prompt_messages[:covers], prompt_messages[-1][1],
                                  client_tools is not None)
        return compaction.compacted_messages(summary, recent, excerpts), False, summary, True

    def _commit_rolling_engine(self, session):
        """Repairs a saved summary to name the exact live session that completed the seeded turn."""
        from . import compaction

        if (self._conversation is None or self._rolling is None
                or self._rolling["conversation"] != self._conversation.id
                or self._rolling["engine"] == session.id):
            return
        state = self._rolling_summary(self._conversation.messages())
        if state is None or state["engine"] == session.id:
            return
        state["engine"] = session.id
        try:
            compaction.save_state(self._conversation.directory, state)
        except (OSError, ValueError) as exc:
            print("moirai: could not save the compacted session engine: %s" % exc, file=sys.stderr)

    def _checkpoint_after_turn(self, model, config, force=False):
        """Closes a completed live session at its post-turn threshold and saves a rolling resume summary."""
        if config is None or (not force and not config.get("post_turn_fraction")):
            return "not_needed"
        session = self._session
        if session is None or self._conversation is None or (
                not force and (session.suspended or session.turns == 0)):
            return "not_needed"
        from . import compaction

        used, limit = _session_usage(self.session_root, session.id)
        if not force and (used is None or not compaction.post_turn_needed(config, used, limit)):
            return "not_needed"
        if (not force and session.awaiting_results and not session.repaired
                and config.get("summary_in_session")
                and self._style(model) == "qwen3_5"
                and compaction.pending_tool_room(config, used, limit)):
            return "not_needed"
        messages = self._conversation.messages()
        state = self._rolling_summary(messages)
        start = state["covers"] if state else 0
        old, _recent = compaction.split(config, messages[start:])
        if not old:
            return "not_needed"
        try:
            summary = self._compact(
                model, old, config, state["summary"] if state else None, limit,
                not session.suspended and not session.awaiting_results and not session.repaired)
        except (OSError, OwnershipError, ValueError, RuntimeError) as exc:
            if force:
                raise EngineError("context compaction failed: %s" % exc) from exc
            print("moirai: post-turn context checkpoint failed; original session retained: %s" % exc,
                  file=sys.stderr)
            return "context checkpoint failed; the live conversation remains usable: %s" % exc
        covers = start + len(old)
        self._rolling = {
            "conversation": self._conversation.id,
            "covers": covers,
            "digest": compaction.digest(messages[:covers]),
            "summary": summary,
            "engine": self._session.id,
        }
        try:
            compaction.save_state(self._conversation.directory, self._rolling)
        except (OSError, ValueError) as exc:
            print("moirai: could not save the post-turn compaction summary: %s" % exc,
                  file=sys.stderr)
        if self._session.awaiting_results:
            self._stop_idle_watch()
            self._watch_for_results(self._session)
        self._note_progress("done")
        self._compaction = {}
        return "saved"

    def compact(self, session_id):
        """Forces a rolling summary checkpoint for one active managed conversation."""
        with self.admission():
            if self._session is None or self._conversation.id != session_id.upper():
                raise OwnershipError("session is not active in this gateway")
            model = self._session.model
            config = self.models[model].get("compaction")
            if config is None:
                raise EngineError("model %s does not support conversation compaction" % model)
            self._stop_idle_watch()
            result = self._checkpoint_after_turn(model, config, force=True)
            self._publish_context_usage(model)
            return result == "saved"

    def fork(self, session_id):
        """Stops one completed conversation and forks its durable state or canonical history."""
        with self.admission():
            if (self._session is None or self._conversation is None
                    or self._conversation.id != session_id.upper()):
                from .maintenance import fork
                return fork(
                    self.ownership_root, session_id, self.models,
                    require_quiescent=False)
            self._stop_idle_watch()
            self._conversation.save()
            try:
                clean = self._drop()
            except (EngineError, OwnershipError, OSError, ValueError) as error:
                recovered = self._make_source_replayable_after_failed_close(
                    session_id)
                raise OwnershipError(
                    "session did not shut down cleanly; the source %s" %
                    ("was kept for replay" if recovered
                     else "needs inspection")) from error
            if not clean:
                recovered = self._make_source_replayable_after_failed_close(
                    session_id)
                raise OwnershipError(
                    "session did not shut down cleanly; the source %s" %
                    ("was kept for replay" if recovered
                     else "needs inspection"))
            from .maintenance import fork
            return fork(
                self.ownership_root, session_id, self.models,
                require_quiescent=False)

    def _make_source_replayable_after_failed_close(self, session_id):
        try:
            conversation = Conversation(
                self.ownership_root, session_id, allow_unclean=True)
            try:
                data = conversation.data
                if (data["complete"] and data["replayable"]
                        and not data["pending"]):
                    from .maintenance import _validate_replay_fork
                    _validate_replay_fork(data)
                    data["status"] = "clean"
                    data["links"] = []
                    conversation.save()
                    return True
            finally:
                conversation.close()
        except (OwnershipError, OSError, ValueError):
            pass
        return False

    def _publish_context_usage(self, model):
        """Publishes the active managed session's real token usage to the live event stream."""
        session, conversation = self._session, self._conversation
        if self.events is None or session is None or conversation is None or not session.managed:
            return
        used, limit = _session_usage(self.session_root, session.id)
        if used is None or limit is None:
            return
        self.events.publish({
            "type": "context_usage",
            "conversation": conversation.id,
            "model": model,
            "used_tokens": used,
            "context_tokens": limit,
            "percent": round(min(100.0, used * 100.0 / limit), 2),
        })

    def _live_excerpts(self, model, config, canonical, client_tools=False):
        """Text to put before the new user message of a live session, or "".

        With `retrieval.per_turn`, a live session that holds the conversation's rolling summary is also
        given, for each question, the earlier messages the summary replaced that bear on it. It costs an
        embedder start and an index of those messages every turn, so it is opt-in.
        """
        from . import compaction
        options = config.get("retrieval")
        if (not options or not options.get("per_turn") or self._session is None
                or not canonical or canonical[-1][0] != "user"):
            return ""
        state = self._rolling_summary(canonical)
        if state is None:
            return ""
        excerpts = self._excerpts(
            model, config, canonical[:state["covers"]], canonical[-1][1], client_tools)
        return compaction.excerpt_text(excerpts, "the question below") + "\n\nThe question:\n" if excerpts else ""

    def _excerpts(self, model, config, summarized, question, client_tools=False):
        """Messages of `summarized` that bear on `question`, as (position, role, text), or [] without retrieval.

        The embedder is started and stopped here: this runs only when an engine session is seeded from a
        summary, and indexing takes seconds even for a very long conversation. A failure costs the
        excerpts, not the turn.
        """
        options = config.get("retrieval")
        if not options:
            return []
        settings = self.models[model]
        if not client_tools and (settings.get("history_memory") is not None
                                 or settings.get("mcp_orchestration") is not None):
            return []  # history search is the model's own tool where it has one; orchestration prompts carry the bare summary
        from . import compaction, history_vectors, retrieval
        mode = options.get("mode", compaction.RETRIEVAL_DEFAULTS["mode"])
        messages = [(role, images.placeholder(content)) for role, content in summarized if role != "system"]
        try:
            if mode == "lexical":
                return retrieval.MessageIndex(None, messages).search(
                    question, options.get("limit", compaction.RETRIEVAL_DEFAULTS["limit"]), mode)
            with history_vectors._embedding(
                    os.path.expanduser(options["model_dir"]),
                    options.get("provider", compaction.RETRIEVAL_DEFAULTS["provider"]),
                    options.get("native_bin") and os.path.expanduser(options["native_bin"]),
                    options.get("native_weights") and os.path.expanduser(options["native_weights"])) as embedder:
                index = retrieval.MessageIndex(embedder, messages)
                return index.search(question, options.get("limit", compaction.RETRIEVAL_DEFAULTS["limit"]),
                                    mode, options.get("min_score", compaction.RETRIEVAL_DEFAULTS["min_score"]))
        except (OwnershipError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            print("moirai: could not find earlier messages for the turn: %s" % exc, file=sys.stderr)
            return []

    def _rolling_summary(self, messages):
        from . import compaction
        state = self._rolling
        if self._conversation is not None and (state is None or state["conversation"] != self._conversation.id):
            # A new process, or another conversation: go on from the summary kept with the record.
            saved = compaction.load_state(self._conversation.directory)
            state = self._rolling = dict(saved, conversation=self._conversation.id) if saved else None
        if (state is None or self._conversation is None
                or state["covers"] >= len(messages)
                or compaction.digest(messages[:state["covers"]]) != state["digest"]):
            return None
        return state

    def _turn_prompt(self, template, prompt_messages, user, reuse, memory, summary,
                     tools=None, client_tools=None, preface="", thinking=None, effort=None, managed=False):
        if client_tools is not None and managed and CATALOG.get(template, {}).get("style") in ("granite_h", "rwkv"):
            # The conversation's record says what the model has read: the tools turn, the messages, the calls
            # and their results, written again whenever the engine session is new.
            if not reuse:
                return wire.encode_segments(render_segments(
                    template, prompt_messages, tools=[tool["function"] for tool in client_tools])), True
            if prompt_messages[-1][0] == "tool":
                from . import mcp_orchestration
                return wire.encode_segments(mcp_orchestration.response(
                    {"tool_call_id": self._session.last_call_id or "call_1", "content": prompt_messages[-1][1]},
                    CATALOG.get(template, {}).get("style"))), True
            return wire.encode_message(preface + user), False
        if client_tools is not None and CATALOG.get(template, {}).get("style") == "qwen3_5":
            from . import mcp_orchestration
            if not reuse:
                # The model's own template lists the tools and writes the earlier calls and their results.
                return wire.encode_segments(render_segments(
                    template, prompt_messages, thinking, effort,
                    tools=mcp_orchestration.qwen_tool_schemas(
                        [dict(tool["function"], inputSchema=tool["function"].get("parameters"))
                         for tool in client_tools]))), True
            tail = self._tail(prompt_messages)
            if prompt_messages[-1][0] == "tool":
                segments = tool_response_segments(
                    template, [content for _, content in prompt_messages[-tail:]], thinking)
            else:
                segments = continuation_segments(template, preface + user, thinking, effort)
            return wire.encode_segments(segments), True
        if client_tools is not None and CATALOG.get(template, {}).get("style") == "muse":
            if not reuse:
                return wire.encode_segments(render_segments(
                    template, prompt_messages, thinking, effort, tools=client_tools)), True
            tail = self._tail(prompt_messages)
            if prompt_messages[-1][0] == "tool":
                calls = prompt_messages[-tail - 1] if tail < len(prompt_messages) else None
                if calls is None or calls[0] != "tool_calls":
                    raise EngineError("Muse tool results need their preceding calls")
                names = [call["name"] for call in json.loads(calls[1])]
                if len(names) != tail:
                    raise EngineError("Muse tool results do not match the preceding calls")
                segments = tool_response_segments(
                    template, [content for _, content in prompt_messages[-tail:]],
                    names=names)
            else:
                segments = continuation_segments(template, preface + user, thinking, effort)
            return wire.encode_segments(segments), True
        if client_tools is not None:
            from . import mcp_orchestration
            if reuse:
                if not user.startswith("{"):    # not a tool's result (the C gateway tells them apart the same way)
                    return wire.encode_message(user), False
                return wire.encode_segments(
                    mcp_orchestration.response(
                        json.loads(user), CATALOG.get(template, {}).get("style"))), True
            normalized = []
            for tool in client_tools:
                copied = dict(tool["function"])
                copied["name"] = tool["function"]["name"]
                copied["inputSchema"] = tool["function"]["parameters"]
                normalized.append(copied)
            return wire.encode_segments(
                mcp_orchestration.client_initial_prompt(
                    user, normalized, CATALOG.get(template, {}).get("style")
                )), True
        if tools is not None and CATALOG.get(template, {}).get("style") == "qwen3_5":
            from . import mcp_orchestration
            # The model's own template lists the tools in the system turn of the whole conversation.
            return wire.encode_segments(render_segments(
                template, prompt_messages, thinking, effort,
                tools=mcp_orchestration.qwen_tool_schemas(tools))), True
        if tools is not None and CATALOG.get(template, {}).get("style") == "muse":
            from . import mcp_orchestration
            return wire.encode_segments(render_segments(
                template, prompt_messages, thinking, effort,
                tools=mcp_orchestration.qwen_tool_schemas(tools))), True
        if tools is not None:
            from . import mcp_orchestration
            catalog = list(tools)
            if memory is not None:
                from . import history_memory
                catalog.append({"name": history_memory.TOOL_NAME,
                                "description": history_memory.TOOL["function"]["description"],
                                "inputSchema": history_memory.TOOL["function"]["parameters"]})
            recent = prompt_messages[1:-1] if summary else ()
            return wire.encode_segments(
                mcp_orchestration.initial_prompt(
                    user, catalog, CATALOG.get(template, {}).get("style"),
                    summary, recent, history=memory is not None)), True
        if memory is None or CATALOG.get(template, {}).get("style") == "qwen3_5":
            # A Qwen3.8 conversation lists the search tool in its own system turn (see tool_catalog).
            return _frame_prompt(template, prompt_messages, reuse, preface, thinking, effort)
        from . import history_memory
        recent = prompt_messages[1:-1] if summary else ()
        prompt = (history_memory.user_prompt(user) if reuse else
                  history_memory.initial_prompt(user, summary, recent))
        return wire.encode_segments(prompt), True

    def _note_progress(self, phase, tokens=None):
        """Tells the client and the event stream how the compaction goes.

        `phase` is "summarizing" (of `part` of `parts`; `tokens` is how many pieces of the summary the model has
        written), "starting" (the new session), "reading" (it reads the summary and the recent messages), "done"
        (it began its reply) or "failed". The same fields reach the stream of a request as an SSE comment (": moirai-progress
        {...}", which a client may ignore, and which keeps the connection alive) and the event stream as
        `compaction_progress`.
        """
        state = self._compaction
        if not state:
            return
        fields = {"phase": phase, "mode": state["mode"], "part": state["part"], "parts": state["parts"]}
        if tokens is not None:
            fields["tokens"] = tokens
        fields["seconds"] = round(time.monotonic() - state["started"], 1)
        if self.events is not None:
            self.events.publish(dict(fields, type="compaction_progress", conversation=self._conversation_id()))
        if self._progress is not None:
            try:
                self._progress(fields)
            except OSError:
                pass    # the client went away; the generation is drained as any is

    def _note_replay_progress(self, fields):
        if self._progress is None:
            return
        try:
            self._progress(fields)
        except OSError:
            pass

    def _begin_part(self, mode, part, parts):
        self._compaction.update(mode=mode, part=part, parts=parts)
        self._note_progress("summarizing", tokens=0)

    def _read_summary(self, session, message, raw, config):
        """Sends `message`, which asks for a summary, to `session` and returns the reply's text."""
        from . import compaction

        pending = {"reasoning": "", "text": ""}
        event_at = {"reasoning": None, "text": None}

        def publish(channel, force=False):
            if self.events is None:
                pending[channel] = ""
                return
            size = len(pending[channel].encode("utf-8"))
            if not pending[channel]:
                return
            if not force and size < COMPACTION_REASONING_EVENT_BYTES and (
                    event_at[channel] is None or
                    time.monotonic() - event_at[channel] < COMPACTION_REASONING_EVENT_INTERVAL):
                return
            while pending[channel]:
                used = 0
                cut = 0
                for cut, character in enumerate(pending[channel], 1):
                    width = len(character.encode("utf-8"))
                    if used + width > COMPACTION_REASONING_EVENT_BYTES:
                        cut -= 1
                        break
                    used += width
                if not cut:
                    cut = 1
                words, pending[channel] = pending[channel][:cut], pending[channel][cut:]
                self.events.publish({
                    "type": channel, "purpose": "compaction",
                    "conversation": self._conversation_id(),
                    "model": session.model, "text": words,
                })
                event_at[channel] = time.monotonic()
                if not force and len(pending[channel].encode("utf-8")) < COMPACTION_REASONING_EVENT_BYTES:
                    break

        try:
            session.send(message, raw=raw)
        except ContextLengthError as exc:
            raise EngineError(str(exc)) from exc
        text, reason, called, pieces, noted = [], None, False, 0, time.monotonic()
        reasoning = saw_reasoning = False
        for event in session.events(self.reply_timeout):
            if event[0] == "end":
                reason = event[1]
            elif event[0] == "progress":
                self._note_replay_progress(event[1])
            elif event[0] == "text":
                channel = "reasoning" if reasoning else "text"
                pending[channel] += event[1]
                if event_at[channel] is None:
                    event_at[channel] = time.monotonic()
                publish(channel)
                if not reasoning:
                    text.append(event[1])
                pieces += 1
                if time.monotonic() - noted >= 1.0:
                    noted = time.monotonic()
                    self._note_progress("summarizing", tokens=pieces)
            elif event[0] == "control":
                if event[1] == "<think>":
                    reasoning = saw_reasoning = True
                elif event[1] == "</think>":
                    publish("reasoning", force=True)
                    reasoning = False
                elif "tool_call" in event[1]:
                    called = True
        publish("reasoning", force=True)
        publish("text", force=True)
        if called:
            raise EngineError("the model answered the summary request with a tool call")
        # ETB: the engine's generation cap cut the reply off; a summary that ends in a whole sentence is kept.
        if reason not in ("ETX", "ETB"):
            raise EngineError("compaction summary did not complete normally")
        summary = "".join(text)
        if reason == "ETB":
            summary = compaction.whole_sentences(summary)
        summary = summary.strip()
        if not summary:
            detail = " after excluding reasoning" if saw_reasoning else ""
            raise EngineError("compaction summary is empty%s" % detail)
        limit = compaction.option(config, "summary_max_chars")
        if len(summary) > limit:
            raise EngineError(
                "compaction summary is too large: %d characters (limit %d)" % (len(summary), limit))
        return summary

    def _summarize_live(self, session, model, config):
        """Asks the live session, which holds the conversation, to summarize it; nothing is read again."""
        from . import compaction

        message, raw = _frame_prompt(
            self.models[model].get("chat_template", model), compaction.live_summary_messages(), True,
            thinking=True, effort=session.effort)
        return self._read_summary(session, message, raw, config)

    def _summarize(self, model, request, config, effort=None):
        """Runs one summary request in a temporary session and returns its text."""
        session = Session(
            model, self.models[model], self.session_root, self.ready_timeout,
            ownership_root=self.ownership_root)
        try:
            message, raw = _frame_prompt(
                self.models[model].get("chat_template", model), request, False,
                thinking=True, effort=effort)
            return self._read_summary(session, message, raw, config)
        finally:
            if session.close():
                _discard_engine_session(self.session_root, session.id)
            else:
                raise OwnershipError("summary session did not shut down cleanly")

    def _compact(self, model, old_messages, config, prior=None, limit=None, live=False):
        """Summarizes `old_messages` after the summary `prior` and moves the chat to a new session.

        `live`: the session still holds the conversation and may be asked to summarize it (`summary_in_session`),
        which costs the reply and nothing else; if it cannot, the older messages are summarized in temporary sessions.
        """
        from . import compaction

        session, self._session = self._session, None
        self._compaction = {"mode": "session", "part": 1, "parts": 1, "started": time.monotonic()}
        try:
            summary = None
            if live and config.get("summary_in_session"):
                try:
                    self._begin_part("session", 1, 1)
                    summary = self._summarize_live(session, model, config)
                except (EngineError, OSError) as exc:
                    print("moirai: the session could not summarize itself (%s); using temporary sessions" % exc,
                          file=sys.stderr)
            if not session.close():
                raise OwnershipError("session did not shut down cleanly before compaction")
            size = compaction.chunk_chars(config, limit)
            if summary is None:
                summary = prior
                runs = compaction.chunks(old_messages, size)
                for number, run in enumerate(runs, 1):
                    self._begin_part("runs", number, len(runs))
                    summary = self._summarize(
                        model, compaction.summary_messages(run, size, summary), config, session.effort)
            self._note_progress("starting")
            old_id = session.id
            replacement = Session(
                model, self.models[model], self.session_root, self.ready_timeout,
                ownership_root=self.ownership_root,
                conversation_id=self._conversation.id)
            replacement.managed = True
            replacement.effort = session.effort
            replacement.thinking = session.thinking
            replacement.tools_key = session.tools_key
            replacement.awaiting_results = session.awaiting_results
            replacement.last_call_id = session.last_call_id
            self._conversation.replace_link(old_id, replacement, self.session_root, None)
            self._session = replacement
            _discard_engine_session(self.session_root, old_id)
            return summary
        except Exception:
            self._note_progress("failed")
            self._compaction = {}
            try:
                self._start_link(model, session.tools_key)
            except Exception:
                self._drop()
            raise

    def _canonical_messages(self, template, messages, reuse, session_id):
        conversation = self._conversation
        if session_id is not None:
            canonical = conversation.messages() + messages
            if not reuse:
                self._validate_replay(template, conversation)
        elif reuse:
            canonical = conversation.messages() + messages[len(messages) - self._tail(messages):]
        else:
            canonical = list(messages)
        spec = CATALOG.get(template, {})
        if (not conversation.data["messages"] and not reuse
                and not any(role == "system" for role, _ in canonical)):
            # The dashboard's default prompt is copied into a new managed conversation; the catalog's default
            # is written down only for ChatML, whose other styles add theirs when they render.
            system = default_system() if session_id is not None else None
            if system is None and spec.get("style") == "chatml":
                system = spec.get("default_system")
            if system:
                canonical.insert(0, ("system", system))
        return canonical

    def _run_turn(self, session, conversation, template, messages, canonical,
                  message, raw_template, reuse, managed, memory, orchestration=None,
                  client_tools=None, compaction=None, stream_tool_output=False):
        assistant, controls, segments, tool_events, called = [], [], [], [], []
        reason = None
        structured_calls = client_tools is not None and (
            self._style(session.model) in ("qwen3_5", "muse") or managed)
        try:
            conversation.begin(messages[-1][1], CATALOG.get(template, {}).get("style") in REPLAY_STYLES)
            try:
                session.send(
                    message, raw=raw_template,
                    replay=not reuse and any(role == "assistant" for role, _ in canonical),
                    rollback_checkpoint=client_tools is not None and
                    self._style(session.model) in CLIENT_TOOL_ROLLBACK_STYLES)
            except ContextLengthError:
                # The engine took none of the prompt, so the turn never happened and the chat can go on.
                conversation.abandon()
                self._drop()
                raise
            if client_tools is not None and self._style(session.model) in ("qwen3_5", "muse"):
                events = self._structured_client_events(
                    session, client_tools, stream=stream_tool_output)
            elif client_tools is not None:
                events = self._client_tool_events(
                    session, client_tools, tool_events, record=not managed,
                    stream=stream_tool_output)
            elif self._style(session.model) == "muse" and orchestration is not None:
                events = self._muse_events(
                    session, conversation, orchestration, tool_events, model=session.model,
                    canonical=canonical, compaction=compaction, template=template,
                    stream=stream_tool_output)
            elif self._style(session.model) == "qwen3_5" and (memory is not None or orchestration is not None):
                events = self._qwen_events(
                    session, conversation, memory, orchestration, tool_events,
                    model=session.model, canonical=canonical, compaction=compaction,
                    template=template, stream=stream_tool_output)
            elif memory is not None and orchestration is not None:
                events = self._combined_events(
                    session, conversation, memory, orchestration, tool_events,
                    stream=stream_tool_output)
            elif memory is not None:
                events = self._memory_events(
                    session, conversation, memory, tool_events, stream=stream_tool_output)
            elif orchestration is not None:
                events = self._mcp_events(
                    session, orchestration, tool_events, stream=stream_tool_output)
            else:
                events = session.events(self.reply_timeout)
            for event in events:
                if event[0] == "_session_replaced":
                    session = event[1]
                    continue
                if event[0] == "_preview":
                    yield event
                    continue
                if event[0] == "_retract_text":
                    yield event
                    continue
                if event[0] == "_collect_preview":
                    for preview in event[1]:
                        self._collect_segment(preview, assistant, controls, segments)
                    continue
                if event[0] == "end":
                    reason = event[1]
                    if reason != "CAN":
                        if not reuse and managed and conversation.data["messages"] and reason == "ETB":
                            raise EngineError("replayed conversation or reply exceeded the engine limit")
                        conversation.finish(canonical, "".join(assistant), controls, segments,
                                            reason, session.id, tool_events,
                                            calls=json.dumps(called, ensure_ascii=False, separators=(",", ":"),
                                                             allow_nan=False)
                                            if called and structured_calls else None,
                                            tools_key=session.tools_key, resumable=not session.repaired)
                        if memory is not None and client_tools is None:
                            try:
                                from .history_memory import update_index
                                update_index(self.ownership_root, conversation.id, memory)
                            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                                yield ("warning", "history indexing failed: %s" % exc)
                elif event[0] == "warning":
                    yield event
                    continue
                elif event[0] == "progress":
                    yield event
                    continue
                else:
                    if event[0] == "client_tool_call":
                        name = event[1]["function"]["name"]
                        arguments = json.loads(event[1]["function"]["arguments"])
                        self._tool_started(session, name, arguments, client_owned=True)
                        called.append({"name": name, "arguments": arguments})
                    else:    # the calls are recorded after the reply, not as part of it
                        self._collect_segment(event, assistant, controls, segments)
                yield event
        except InvalidToolOutputError:
            conversation.abandon()
            raise
        except ReplyTimeoutError:
            self._reject_client_turn(conversation, session)
            raise
        except BaseException:
            session.healthy = False
            self._drop()
            raise
        if reason == "CAN":
            self._drop()
        else:
            session.messages = list(messages) + [("assistant", "".join(assistant))]
            if called and self._style(session.model) in ("qwen3_5", "muse"):
                # The calls follow the reply as the next request's history has them (see server.chat_messages).
                session.messages.append(("tool_calls", json.dumps(
                    called, ensure_ascii=False, separators=(",", ":"), allow_nan=False)))
            if called and managed:
                session.awaiting_results = True
                warning = self._watch_for_results(session)
                if warning:
                    yield ("warning", warning)
                else:
                    warning = self._stop_after_every_turn(session)
                    if warning:
                        yield ("warning", warning)
            elif managed:
                warning = self._stop_after_every_turn(session)
                if warning:
                    yield ("warning", warning)

    def _reject_client_turn(self, conversation, session):
        failed_session = session.id
        conversation.reject_reply()
        session.healthy = False
        self._drop()
        _discard_engine_session(self.session_root, failed_session)

    # ---- a conversation that waits for the client's tool results ----

    @staticmethod
    def _check_results(conversation, messages):
        """A managed conversation takes the results of tool calls only for the calls of the reply it ends with, all
        of them."""
        last = conversation.messages()[-1:]
        if not last or last[0][0] != "tool_calls":
            raise OwnershipError("the conversation is not waiting for the results of tool calls")
        calls = len(json.loads(last[0][1]))
        if calls != len(messages):
            raise OwnershipError("the reply made %d tool call(s): send the result of each, not %d result(s)"
                                 % (calls, len(messages)))

    def _wait_again_for_results(self, conversation):
        """Puts back what a request that was refused had cleared: the conversation still waits for its results."""
        session = self._session
        last = conversation.messages()[-1:]
        if session is not None and not session.suspended and last and last[0][0] == "tool_calls":
            session.awaiting_results = True
            self._watch_for_results(session)

    def _watch_for_results(self, session):
        """Stops a waiting engine immediately when configured, otherwise watches the configured idle timeout."""
        config = self.models[session.model].get("pressure_suspend") or {}
        if config.get("client_tool_stop_on_call"):
            self._stop_idle_watch()
            if session.suspend():
                self._publish_suspended("client tool call; automatic stop is enabled")
                return None
            self._drop()
            return "the model could not be stopped after its tool call; the next request will resume it by replay"
        seconds = config.get("client_tool_idle_seconds")
        if seconds is None:
            return None
        stop = self._idle = threading.Event()
        threading.Thread(target=self._suspend_when_idle, args=(stop, session, seconds), daemon=True).start()
        return None

    def _stop_idle_watch(self):
        stop, self._idle = self._idle, None
        if stop is not None:
            stop.set()

    def _suspend_when_idle(self, stop, session, seconds):
        from .pressure import under_pressure

        while not stop.wait(seconds):    # without pressure the wait goes on: it may come later
            try:
                if not under_pressure(resources.system_memory()):
                    continue
            except (OSError, RuntimeError, subprocess.SubprocessError):
                continue
            try:
                with self.admission(immediate=True):
                    if stop.is_set() or self._session is not session:
                        return
                    self._idle = None
                    if session.suspend():
                        self._publish_suspended("memory pressure while the client runs its tools")
                    else:
                        self._drop()
                    return
            except EngineError:
                continue    # a request is running, or the gateway is closing (the wait then ends)

    def _stop_after_every_turn(self, session):
        """Stops a managed engine after a completed turn, tool calls or not, when configured.

        Returns a warning to show the client when the stop did not shut the engine down cleanly."""
        config = self.models[session.model].get("pressure_suspend") or {}
        if not config.get("client_tool_stop_on_every_turn") or session.suspended:
            return None
        self._stop_idle_watch()
        if session.suspend():
            self._publish_suspended("turn complete; automatic stop is enabled")
            return None
        self._drop()
        return "the model could not be stopped after its turn; the next request will resume it by replay"

    def _publish_suspended(self, reason):
        if self.events is not None:
            self.events.publish({"type": "suspended", "conversation": self._conversation_id(), "reason": reason})

    def suspend(self, session_id):
        """Stops the engine of the open conversation `session_id` at its client's request, while the client runs the
        tools its last reply called; the next request starts it again. Suspending a suspended conversation is fine."""
        try:
            with self.admission(immediate=True):
                session = self._session
                if session is None or not session.managed or self._conversation.id != session_id.upper():
                    raise OwnershipError("session is not active in this gateway")
                if session.suspended:
                    return
                if not session.awaiting_results:
                    raise OwnershipError("the conversation is not waiting for the results of tool calls")
                self._stop_idle_watch()
                if not session.suspend():
                    self._drop()
                    raise OwnershipError("session did not shut down cleanly")
                self._publish_suspended("requested by the client while it runs its tools")
        except BusyError as exc:
            raise OwnershipError("the gateway is busy: %s" % exc) from exc

    def _memory_events(self, session, conversation, memory, tool_events, stream=True):
        from . import history_memory

        evidence = {"best": None, "attempted": False}
        for round_number in range(history_memory.MAX_ROUNDS + 1):
            may_replace = evidence["attempted"] and memory.get("evidence_model_dir")
            events, reason, streamed, _provisional = yield from self._streamed_tool_reply(
                session, "history memory model output", stream=stream and not may_replace)
            reply, call = self._split_call(events)
            if call is None:
                if streamed and not may_replace:
                    yield ("_collect_preview", reply[:streamed])
                yield from self._final_events(
                    reply if may_replace else reply[streamed:],
                    reason, memory, evidence, True)
                return
            if reason != "ETX":
                raise EngineError("history tool request did not complete")
            try:
                query = history_memory.parse_call(call)
            except (ValueError, RecursionError) as exc:
                raise EngineError("invalid history tool request: %s" % exc) from exc
            if round_number == history_memory.MAX_ROUNDS:
                raise EngineError("history tool request limit exceeded")
            session = yield from self._history_round(
                session, conversation, memory, query, tool_events, evidence)

    @staticmethod
    def _final_events(events, reason, memory, evidence, may_replace):
        """The model's final reply, or the verified excerpt when an evidence model checks searches."""
        from . import history_memory

        if may_replace and evidence["attempted"] and memory.get("evidence_model_dir"):
            if evidence["best"] is not None:
                yield ("text", evidence["best"]["answer"])
            else:
                yield ("text", history_memory.UNSUPPORTED_ANSWER)
        else:
            yield from events
        yield ("end", reason)

    def _history_round(self, session, conversation, memory, query, tool_events, evidence):
        """Runs one history search and sends its result to the model. Yields warnings and returns the
        session, which a suspend for memory pressure replaces."""
        from . import history_memory

        evidence["attempted"] = True
        started = self._tool_started(session, history_memory.TOOL_NAME, {"query": query})
        session, suspended = self._suspend_for_memory_pressure(session)
        try:
            history_memory.update_index(self.ownership_root, conversation.id, memory)
            result = history_memory.search(self.ownership_root, conversation.id, memory, query)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            warning = "history retrieval failed: %s" % exc
            yield ("warning", warning)
            result = {"error": warning}
        else:
            if memory.get("evidence_model_dir"):
                try:
                    from .history_evidence import ExtractiveEvidence
                    with ExtractiveEvidence(
                            memory["evidence_model_dir"],
                            memory["evidence_native_bin"],
                            memory["evidence_native_weights"],
                            memory.get("evidence_null_margin", 1.0)) as verifier:
                        found = verifier.verify(
                            conversation.data["pending_user"], result)
                    result["evidence"] = found
                    if (found["status"] == "supported" and
                            (evidence["best"] is None
                             or found["margin"] > evidence["best"]["margin"])):
                        evidence["best"] = found
                except (OSError, ValueError, RuntimeError) as exc:
                    yield ("warning", "history evidence verification failed: %s" % exc)
        self._tool_finished(session, started, history_memory.TOOL_NAME, "error" not in result, result)
        tool_events.append({"name": history_memory.TOOL_NAME,
                            "arguments": {"query": query}, "result": result})
        if suspended:
            session = self._resume_after_memory_pressure(session)
        session.send(wire.encode_segments(history_memory.tool_response(result)), raw=True)
        return session

    def _mcp_events(self, session, config, tool_events, stream=True):
        from . import mcp_orchestration

        registry, tools = mcp_orchestration.discover(config, self.mcp_servers)
        allowed = self._orchestration_tools or {tool["name"] for tool in tools}
        for round_number in range(config.get("max_rounds", mcp_orchestration.MAX_ROUNDS) + 1):
            events, reason, streamed, provisional = yield from self._streamed_tool_reply(
                session, "MCP model output", stream=stream)
            reply, call = self._split_call(events)
            if call is None:
                if streamed:
                    yield ("_collect_preview", reply[:streamed])
                yield from reply[streamed:]
                yield ("end", reason)
                return
            if reason != "ETX":
                raise EngineError("MCP tool request did not complete")
            if round_number == config.get("max_rounds", mcp_orchestration.MAX_ROUNDS):
                raise EngineError("MCP tool request limit exceeded")
            self._mcp_round(session, registry, allowed, call, tool_events)

    def _style(self, model):
        return CATALOG.get(self.models.get(model, {}).get("chat_template", model), {}).get("style")

    def _wake_env(self, qualified):
        """The conversation's context for the wake-up server, in the environment of its process; {} for another."""
        if (self.wakeups is None or qualified.split("/", 1)[0] != self.wakeups["server"]
                or self._conversation is None or self._session is None):
            return {}
        env = {"MOIRAI_WAKE_STATE": self.wakeups["state_file"],
               "MOIRAI_WAKE_CONVERSATION": self._conversation.id,
               "MOIRAI_WAKE_MAX_PER_DAY": str(self.wakeups["max_per_day"]),
               "MOIRAI_WAKE_MODEL": self._session.model}
        if self._wake_turn:
            env["MOIRAI_WAKE_TURN"] = "1"
        return env

    def wake(self, entry, message, on_start):
        """Runs the turn a fired wake-up asks for in its conversation; returns {"text", "finish"}.

        Raises WakeDeferred while the gateway cannot take it (a request is running, another conversation is
        active, the conversation is owned elsewhere), and on_start() is called once the turn is certain to run,
        which is when the wake-up counts as delivered.
        """
        from .wakeups import WakeDeferred, WakeError

        model = entry.get("model")
        if not model or model not in self.models:
            raise WakeError("the model of the wake-up is not configured: %s" % model)
        try:
            with self.admission(immediate=True):
                if self._session is not None and (not self._session.managed
                                                  or self._conversation.id != entry["conversation"]):
                    raise WakeDeferred("another session is active in the gateway")
                self._wake_turn = True
                try:
                    return self._run_wake(entry, message, model, on_start)
                finally:
                    self._wake_turn = False
        except BusyError as exc:
            raise WakeDeferred(str(exc)) from exc
        except OwnershipError as exc:
            raise WakeDeferred(str(exc)) from exc

    def _run_wake(self, entry, message, model, on_start):
        text, finish = [], None
        generation = self.generate(model, [("user", message)], session_id=entry["conversation"], _admitted=True)
        for event in generation:
            if event[0] == "session":
                if not on_start():
                    raise EngineError("the wake-up was cancelled")  # cancelled while it waited: nothing was run yet
            elif event[0] == "text":
                text.append(event[1])
            elif event[0] == "end":
                finish = event[1]
        if finish == "CAN":
            raise EngineError("the backend failed while generating")
        return {"text": "".join(text), "finish": finish}

    EVENT_TEXT_BYTES = 2000

    @staticmethod
    def _event_text(value):
        """`value` as compact JSON (or the text itself), cut to EVENT_TEXT_BYTES bytes: (text, was_cut)."""
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        data = text.encode("utf-8")
        if len(data) <= Coordinator.EVENT_TEXT_BYTES:
            return text, False
        return data[:Coordinator.EVENT_TEXT_BYTES].decode("utf-8", "ignore"), True

    def _tool_started(self, session, name, arguments, client_owned=False):
        """Publishes a model's tool call as it starts; returns what `_tool_finished` needs."""
        call = next(self._tool_calls)
        if self.events is not None:
            text, cut = self._event_text(arguments)
            event = {"type": "tool_call", "call": call, "conversation": self._conversation_id(),
                     "model": session.model, "tool": name, "arguments": text, "truncated": cut}
            if client_owned:
                event["owner"] = "client"
            self.events.publish(event)
        return call, time.monotonic()

    def _tool_finished(self, session, started, name, ok, result):
        """Publishes how a tool call ended: `ok`, and the result (or the error) as text."""
        if self.events is None:
            return
        call, began = started
        text, cut = self._event_text(result)
        self.events.publish({"type": "tool_result", "call": call, "conversation": self._conversation_id(),
                             "model": session.model, "tool": name, "ok": bool(ok),
                             "seconds": round(time.monotonic() - began, 3), "result": text, "truncated": cut})

    def _conversation_id(self):
        return self._conversation.id if self._conversation is not None else ""

    def _mcp_round(self, session, registry, allowed, events, tool_events):
        """Runs the MCP tool a reply asked for and sends its result to the model."""
        from . import mcp_orchestration

        started = None
        name = None
        try:
            name, arguments = mcp_orchestration.parse_call(events, allowed)
            started = self._tool_started(session, name, arguments)
            tool_started = time.monotonic()
            try:
                result = mcp_orchestration.call(registry, name, arguments, self._wake_env(name))
            finally:
                self.note_mcp_tool_call(tool_started)
            framed = mcp_orchestration.response({
                "tool": name, "result": result["result"],
            }, CATALOG.get(self.models.get(session.model, {}).get(
                "chat_template", session.model), {}).get("style"))
        except (ValueError, OSError, RuntimeError) as exc:
            if started is not None:
                self._tool_finished(session, started, name, False, str(exc))
            raise EngineError("invalid or failed MCP tool call: %s" % exc) from exc
        self._tool_finished(session, started, name, not result["result"].get("isError"), result["result"])
        tool_events.append({"name": name, "arguments": arguments,
                            "result": result["result"]})
        session.send(wire.encode_segments(framed), raw=True)

    def _qwen_events(self, session, conversation, memory, config, tool_events,
                     model=None, canonical=None, compaction=None, template=None,
                     stream=True):
        """A Qwen3.8 turn with history search and/or MCP tools: a reply that calls them is not shown, the results of
        its calls (in order) go back in one turn, and the first reply that makes no call is the answer."""
        from . import history_memory, mcp_orchestration

        registry, schemas, allowed, mcp_limit = None, {}, set(), 0
        catalog = []
        if config is not None:
            registry, tools = mcp_orchestration.discover(config, self.mcp_servers)
            catalog.extend(tools)
            allowed = self._orchestration_tools or {tool["name"] for tool in tools}
            schemas = {tool["name"]: tool.get("inputSchema") for tool in tools}
            mcp_limit = config.get("max_rounds", mcp_orchestration.MAX_ROUNDS)
        callable_tools = {name: schemas.get(name) for name in allowed}
        if memory is not None:
            callable_tools[history_memory.TOOL_NAME] = history_memory.TOOL["function"]["parameters"]
            catalog.append(history_memory.qwen_tool())
        template = template or self.models.get(session.model, {}).get("chat_template", session.model)
        history_calls = mcp_rounds = 0
        continuation = []
        while True:
            events, reason, streamed, provisional = yield from self._streamed_tool_reply(
                session, "tool model output", stream=stream)
            reply, call = self._split_qwen_call(events)
            if call is None:
                if streamed:
                    yield ("_collect_preview", reply[:streamed])
                yield from reply[streamed:]
                yield ("end", reason)
                return
            if reason != "ETX":
                raise EngineError("tool request did not complete")
            try:
                calls = mcp_orchestration.parse_qwen_calls(call, callable_tools)
            except ValueError as exc:
                raise EngineError("invalid or failed MCP tool call: %s" % exc) from exc
            if any(name != history_memory.TOOL_NAME for name, _ in calls):
                if mcp_rounds == mcp_limit:
                    raise EngineError("MCP tool request limit exceeded")
                mcp_rounds += 1
            texts = []
            for name, arguments in calls:
                if name == history_memory.TOOL_NAME:
                    if history_calls == history_memory.MAX_ROUNDS:
                        raise EngineError("history tool request limit exceeded")
                    history_calls += 1
                    session, text = yield from self._qwen_history_search(
                        session, conversation, memory, arguments, tool_events)
                else:
                    text = self._qwen_mcp_call(session, registry, name, arguments, tool_events)
                texts.append(text)
            assistant = "".join(
                text for kind, text in reply
                if kind == "text" or (kind == "control" and text in ("<think>", "</think>")))
            continuation.extend([
                ("assistant", assistant),
                ("tool_calls", json.dumps([
                    {"name": name, "arguments": arguments}
                    for name, arguments in calls
                ], ensure_ascii=False, separators=(",", ":"), allow_nan=False)),
                *[("tool", text) for text in texts],
            ])
            response = wire.encode_segments(tool_response_segments(template, texts, session.thinking))
            replacement = self._checkpoint_tool_continuation(
                model, session, template, canonical, continuation, catalog, compaction, response)
            if replacement is None:
                session.send(response, raw=True)
            else:
                session = replacement
                yield ("warning", "conversation context compacted; canonical history remains unchanged")
                yield ("_session_replaced", session)

    def _muse_events(self, session, conversation, config, tool_events,
                     model=None, canonical=None, compaction=None, template=None,
                     stream=True):
        """A Muse turn with configured MCP tools, using one named ATEM call per model message."""
        from . import mcp_orchestration

        registry, tools = mcp_orchestration.discover(config, self.mcp_servers)
        schemas = {tool["name"]: tool.get("inputSchema") for tool in tools}
        allowed = self._orchestration_tools or set(schemas)
        callable_tools = {name: schemas.get(name) for name in allowed}
        limit = config.get("max_rounds", mcp_orchestration.MAX_ROUNDS)
        continuation = []
        rounds = 0
        template = template or self.models.get(session.model, {}).get("chat_template", session.model)
        while True:
            events, reason, streamed, provisional = yield from self._streamed_tool_reply(
                session, "MCP model output", stream=stream)
            reply, call = self._split_qwen_call(events)
            if call is None:
                if streamed:
                    yield ("_collect_preview", reply[:streamed])
                yield from reply[streamed:]
                yield ("end", reason)
                return
            if reason != "ETX":
                raise EngineError("MCP tool request did not complete")
            try:
                calls = mcp_orchestration.parse_muse_calls(
                    call, callable_tools, max_calls=mcp_orchestration.MAX_MUSE_MCP_CALLS)
            except ValueError as exc:
                raise EngineError("invalid or failed MCP tool call: %s" % exc) from exc
            if rounds == limit:
                raise EngineError("MCP tool request limit exceeded")
            rounds += 1
            texts = [
                self._qwen_mcp_call(session, registry, name, arguments, tool_events)
                for name, arguments in calls
            ]
            assistant = "".join(
                text for kind, text in reply
                if kind == "text" or (kind == "control" and text in ("<think>", "</think>")))
            continuation.extend([
                ("assistant", assistant),
                ("tool_calls", json.dumps([
                    {"name": name, "arguments": arguments}
                    for name, arguments in calls
                ], ensure_ascii=False, separators=(",", ":"), allow_nan=False)),
                *[("tool", text) for text in texts],
            ])
            response = wire.encode_segments(tool_response_segments(
                template, texts, names=[name for name, _ in calls]))
            replacement = self._checkpoint_tool_continuation(
                model, session, template, canonical, continuation, tools, compaction, response)
            if replacement is None:
                session.send(response, raw=True)
            else:
                session = replacement
                yield ("warning", "conversation context compacted; canonical history remains unchanged")
                yield ("_session_replaced", session)

    def _checkpoint_tool_continuation(self, model, session, template, canonical,
                                      continuation, catalog, config, response):
        """Replay an internal Qwen tool round in a compacted replacement session when its usage crosses the
        post-turn threshold. The call and all of its results remain recent; only older canonical messages are
        summarized."""
        if config is None or not config.get("post_turn_fraction") or not canonical:
            return None
        from . import compaction, mcp_orchestration

        used, limit = _session_usage(self.session_root, session.id)
        projected = compaction.wire_tokens(config, response)
        if used is None or not compaction.post_turn_needed(config, used + projected, limit):
            return None
        state = self._rolling_summary(canonical)
        start = state["covers"] if state else 0
        old, recent = compaction.split(config, canonical[start:])
        if not old:
            raise EngineError("tool-boundary context checkpoint cannot preserve recent messages")
        try:
            summary = self._compact(
                model, old, config, state["summary"] if state else None, limit, False)
        except (OSError, OwnershipError, ValueError, RuntimeError) as exc:
            raise EngineError("tool-boundary context checkpoint failed: %s" % exc) from exc
        covers = start + len(old)
        self._rolling = {
            "conversation": self._conversation.id,
            "covers": covers,
            "digest": compaction.digest(canonical[:covers]),
            "summary": summary,
            "engine": self._session.id,
        }
        try:
            compaction.save_state(self._conversation.directory, self._rolling)
        except (OSError, ValueError) as exc:
            print("moirai: could not save the tool-boundary compaction summary: %s" % exc,
                  file=sys.stderr)
        excerpts = self._excerpts(
            model, config, canonical[:covers],
            next((content for role, content in reversed(canonical) if role == "user"), ""))
        seeded = compaction.compacted_messages(summary, list(recent) + continuation, excerpts)
        rendered = render_segments(
            template, seeded, self._session.thinking, self._session.effort,
            tools=mcp_orchestration.qwen_tool_schemas(catalog))
        if rendered is None:
            raise EngineError("tool-boundary checkpoint cannot render the replacement prompt")
        self._session.send(wire.encode_segments(rendered), raw=True, replay=True)
        self._note_progress("reading")
        return self._session

    def _qwen_mcp_call(self, session, registry, name, arguments, tool_events):
        """Runs one MCP tool a Qwen3.8 reply called; returns the text the model is shown of the result."""
        from . import mcp_orchestration

        started = self._tool_started(session, name, arguments)
        tool_started = time.monotonic()
        try:
            result = mcp_orchestration.call(registry, name, arguments, self._wake_env(name))
            text = mcp_orchestration.qwen_result_text(result["result"])
        except (ValueError, OSError, RuntimeError) as exc:
            self._tool_finished(session, started, name, False, str(exc))
            raise EngineError("invalid or failed MCP tool call: %s" % exc) from exc
        finally:
            self.note_mcp_tool_call(tool_started)
        self._tool_finished(session, started, name, not result["result"].get("isError"), result["result"])
        tool_events.append({"name": name, "arguments": arguments, "result": result["result"]})
        return text

    def _qwen_history_search(self, session, conversation, memory, arguments, tool_events):
        """Runs one history search a Qwen3.8 reply called. Yields warnings and returns (session, the text the model is
        shown of the result); a failed search shows the model an error, never made-up excerpts."""
        from . import history_memory

        try:
            query = history_memory.qwen_query(arguments)
        except ValueError as exc:
            raise EngineError("invalid history tool request: %s" % exc) from exc
        started = self._tool_started(session, history_memory.TOOL_NAME, {"query": query})
        session, suspended = self._suspend_for_memory_pressure(session)
        try:
            history_memory.update_index(self.ownership_root, conversation.id, memory)
            result = history_memory.search(self.ownership_root, conversation.id, memory, query)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            warning = "history retrieval failed: %s" % exc
            yield ("warning", warning)
            result = {"error": warning}
        self._tool_finished(session, started, history_memory.TOOL_NAME, "error" not in result, result)
        tool_events.append({"name": history_memory.TOOL_NAME, "arguments": {"query": query}, "result": result})
        if suspended:
            session = self._resume_after_memory_pressure(session)
        return session, history_memory.qwen_result_text(result)

    @staticmethod
    def _split_qwen_call(events):
        """(reply, call) for a Qwen3.8 reply; its template lets reasoning and words come before a call.

        What comes before the call is not shown: only the reply that makes no call is. A call that is only
        markers and white space (the model began one and stopped) is no call.
        """
        opening, closing = ("control", "<tool_call>"), ("control", "</tool_call>")
        if opening not in events:
            return (events, None) if closing not in events else ([], events)
        index = events.index(opening)
        if all(event in (opening, closing) or (event[0] == "text" and not event[1].strip())
               for event in events[index:]):
            return events[:index], None
        return events[:index], events[index:]

    def _combined_events(self, session, conversation, memory, config, tool_events,
                         stream=True):
        """Both tool sets in one session: each call is a history search or an MCP tool, by its name.

        Each kind has its own limit. A verified excerpt replaces the final answer only when no MCP tool
        ran, because then the model's answer builds on more than the excerpts.
        """
        from . import history_memory, mcp_orchestration

        registry, tools = mcp_orchestration.discover(config, self.mcp_servers)
        allowed = self._orchestration_tools or {tool["name"] for tool in tools}
        mcp_limit = config.get("max_rounds", mcp_orchestration.MAX_ROUNDS)
        evidence = {"best": None, "attempted": False}
        history_calls = mcp_calls = 0
        while True:
            may_replace = (
                mcp_calls == 0 and evidence["attempted"] and memory.get("evidence_model_dir"))
            events, reason, streamed, provisional = yield from self._streamed_tool_reply(
                session, "tool model output", stream=stream and not may_replace)
            reply, call = self._split_call(events)
            if call is None:
                if streamed and not may_replace:
                    yield ("_collect_preview", reply[:streamed])
                yield from self._final_events(
                    reply if may_replace else reply[streamed:],
                    reason, memory, evidence, mcp_calls == 0)
                return
            if reason != "ETX":
                raise EngineError("tool request did not complete")
            try:
                query = history_memory.parse_call(call)
            except (ValueError, RecursionError):
                query = None
            if query is not None:
                if history_calls == history_memory.MAX_ROUNDS:
                    raise EngineError("history tool request limit exceeded")
                history_calls += 1
                session = yield from self._history_round(
                    session, conversation, memory, query, tool_events, evidence)
            else:
                if mcp_calls == mcp_limit:
                    raise EngineError("MCP tool request limit exceeded")
                mcp_calls += 1
                self._mcp_round(session, registry, allowed, call, tool_events)

    def _client_tool_events(self, session, tools, tool_events, record=True, stream=True):
        from . import mcp_orchestration

        allowed = {tool["function"]["name"] for tool in tools}
        events, reason, streamed, provisional = yield from self._streamed_tool_reply(
            session, "client tool model output", stream=stream,
            stream_reasoning=True)
        reply, call = self._split_call(events)
        if call is None:
            if streamed:
                yield ("_collect_preview", reply[:streamed])
            yield from reply[streamed:]
            yield ("end", reason)
            return
        if reason != "ETX":
            if provisional:
                yield ("_retract_text", None)
            raise InvalidToolOutputError("client tool request did not complete")
        try:
            name, arguments = mcp_orchestration.parse_call(
                call, allowed, allow_string_arguments=True)
        except ValueError as exc:
            if provisional:
                yield ("_retract_text", None)
            raise InvalidToolOutputError("invalid client tool request: %s" % exc) from exc
        call_id = "call_" + __import__("uuid").uuid4().hex
        call = {
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(
                arguments, ensure_ascii=True, allow_nan=False)},
        }
        session.last_call_id = call_id
        if record:    # a managed conversation keeps the calls as messages, which replay, and not as tool events
            tool_events.append({"name": name, "arguments": arguments,
                                "result": {"client_owned": True,
                                           "tool_call_id": call_id}})
        yield ("client_tool_call", call)
        yield ("end", "TOOL")

    def _structured_client_events(self, session, tools, stream=True):
        """Streams ordinary prefix text, but holds call markers and bodies until validation."""
        from . import mcp_orchestration

        muse = self._style(session.model) == "muse"
        schemas = {tool["function"]["name"]: tool["function"].get("parameters") for tool in tools}
        events, reason, streamed, provisional = yield from self._streamed_tool_reply(
            session, "client tool model output", stream=stream,
            stream_reasoning=True)
        reply, call = self._split_qwen_call(events)
        if call is None:
            if streamed:
                yield ("_collect_preview", reply[:streamed])
            yield from reply[streamed:]
            yield ("end", reason)
            return
        if reason != "ETX":
            if provisional:
                yield ("_retract_text", None)
            raise InvalidToolOutputError("client tool request did not complete")
        try:
            if muse:
                calls = mcp_orchestration.parse_muse_calls(
                    call, schemas, max_calls=mcp_orchestration.MAX_MUSE_CLIENT_CALLS,
                    client_owned=True)
            else:
                calls = mcp_orchestration.parse_qwen_calls(
                    call, schemas, max_calls=mcp_orchestration.MAX_QWEN_CLIENT_CALLS,
                    client_owned=True)
        except ValueError as exc:
            if provisional:
                yield ("_retract_text", None)
            if os.environ.get("MOIRAI_DEBUG_TOOL_CALLS"):
                detail = repr(call)
                if len(detail) > 2000:
                    detail = detail[:2000] + "..."
                print("moirai: rejected %sclient tool frame: %s" % ("Muse " if muse else "", detail), file=sys.stderr)
            raise InvalidToolOutputError("invalid client tool request: %s" % exc) from exc
        if streamed:
            yield ("_collect_preview", reply[:streamed])
        yield from reply[streamed:]
        for name, arguments in calls:
            call_id = "call_" + __import__("uuid").uuid4().hex
            yield ("client_tool_call", {
                "id": call_id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(
                    arguments, ensure_ascii=True, allow_nan=False)}})
        yield ("end", "TOOL")

    @staticmethod
    def _split_call(events):
        """(reply, call): the model's reply, or the call it made (None when it made no call).

        A call that is only markers and whitespace (the model began one and stopped) is no call: the
        words before it are the reply. Words before a call that says something stay a framing error,
        which the parsers report.
        """
        opening, closing = ("control", "<tool_call>"), ("control", "</tool_call>")
        if opening not in events:
            return (events, None) if closing not in events else ([], events)
        index = events.index(opening)
        if all(event in (opening, closing) or (event[0] == "text" and not event[1].strip())
               for event in events[index:]):
            return events[:index], None
        return [], events

    def _streamed_tool_reply(self, session, description, stream=True, stream_reasoning=None):
        """Streams a model's ordinary output prefix; call markers and their bodies stay private until parsed."""
        if stream_reasoning is None:
            stream_reasoning = stream
        events, size, reason, streamed, provisional = [], 0, None, 0, False
        call_seen = False
        muse = self._style(session.model) == "muse"
        reasoning = not muse and session.thinking is not False
        for event in session.events(self.reply_timeout):
            if event[0] == "end":
                reason = event[1]
                break
            if event[0] == "progress":
                yield event
                continue
            size += len(event[1].encode("utf-8"))
            if size > 256 * 1024:
                raise EngineError(description + " exceeds the size limit")
            at = len(events)
            if muse and event == ("control", "<think>"):
                reasoning = True
            if event == ("control", "<tool_call>"):
                call_seen = True
            preview_reasoning = stream_reasoning and reasoning and (
                event[0] == "text" or event in (("control", "<think>"), ("control", "</think>")))
            preview_text = stream and not reasoning and event[0] == "text"
            if not call_seen and at == streamed and (preview_reasoning or preview_text):
                yield ("_preview", event)
                streamed += 1
                provisional = provisional or preview_text
            if event == ("control", "</think>"):
                reasoning = False
            events.append(event)
        if reason is None:
            raise EngineError(description + " reply did not end")
        return events, reason, streamed, provisional

    def _suspend_for_memory_pressure(self, session):
        config = self.models.get(session.model, {}).get("pressure_suspend")
        if config is None or not (
                "min_tool_seconds" in config or "estimated_tool_seconds" in config):
            return session, False
        from .pressure import should_suspend
        try:
            memory = resources.system_memory()
        except (OSError, RuntimeError, subprocess.SubprocessError):
            return session, False
        if not should_suspend(
                memory, config.get("estimated_tool_seconds"), True, config):
            return session, False
        if not session.close():
            raise EngineError("model did not suspend cleanly before tool execution")
        self._session = None
        return session, True

    def _resume_after_memory_pressure(self, suspended_session):
        self._start_link(suspended_session.model, suspended_session.tools_key)
        if self._session is None or self._session.id != suspended_session.id:
            raise EngineError("suspended model did not resume the same engine session")
        self._session.healthy = True
        return self._session

    @staticmethod
    def _collect_segment(event, assistant, controls, segments):
        segments.append({"type": event[0], "value": event[1]})
        if event[0] == "text":
            assistant.append(event[1])
        elif event[0] == "control":
            controls.append(event[1])
            if event[1] in ("think", "/think"):
                assistant.append("<%s>" % event[1])
            elif event[1] in ("<think>", "</think>"):
                assistant.append(event[1])  # the gateways keep the reasoning's markers in the reply

    @staticmethod
    def _validate_replay(template, conversation):
        if not conversation.data["complete"]:
            raise OwnershipError("legacy conversation is incomplete and cannot be migrated")
        if not conversation.data["messages"]:
            return
        if not conversation.data["replayable"]:
            raise OwnershipError("source template does not support safe conversation replay")
        # Qwen3.8's template reads a reply's reasoning from the <think> markers in its text.
        ignored = ("think", "/think", "<think>", "</think>") if CATALOG.get(template, {}).get("style") == "qwen3_5" else ()
        if not capabilities(template)["vision"] and any(
                images.names(message["content"]) for message in conversation.data["messages"]):
            raise OwnershipError("conversation contains pictures and the target model cannot take them")
        if any([c for c in message.get("controls") or () if c not in ignored] or message.get("tool_events")
               for message in conversation.data["messages"]):
            raise OwnershipError("conversation contains model-specific control tokens or tool events "
                                 "and cannot be migrated")
        if CATALOG.get(template, {}).get("style") not in REPLAY_STYLES:
            raise OwnershipError("target model does not have a supported lossless replay template")

    def open_managed(self, model, session_id="new"):
        with self._lock:
            if self._closing.is_set():
                raise EngineError(SHUTTING_DOWN)
            if model not in self.models:
                raise EngineError("unknown model: " + model)
            if not self.models[model].get("shutdown"):
                raise EngineError("managed sessions require a configured shutdown command")
            self._select_session(model, [], session_id)
            return self._conversation.id

    @staticmethod
    def _tail(messages):
        """How many messages at the end are new to a live session: the results of a reply's tool calls
        together, else the one user message."""
        count = 0
        while count < len(messages) and messages[-1 - count][0] == "tool":
            count += 1
        return count or 1


    def _tools_key(self, model, client_tools, managed=False):
        """What a live session was given as the client's tools, for a model that lists them in its first turn
        (Qwen3.8; Granite-H and RWKV-7 in a managed conversation): a session of other tools is started over."""
        if client_tools is None or not (self._style(model) in ("qwen3_5", "muse")
                                        or (managed and self._style(model) in ("granite_h", "rwkv"))):
            return None
        functions = [{"name": tool["function"]["name"],
                      "description": tool["function"].get("description", ""),
                      "parameters": tool["function"].get("parameters", {})}
                     for tool in client_tools]
        canonical = _canonical_json(functions)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _select_session(self, model, messages, session_id, effort=None, tools_key=None):
        session = self._session
        if session_id is not None:
            return self._select_managed_session(model, session_id, tools_key)
        if session is not None and session.managed:
            raise OwnershipError("release the active managed session first")
        reuse = (session is not None and not session.repaired and session.model == model
                 and messages[:len(messages) - self._tail(messages)] == session.messages
                 and (effort or "xhigh") == (session.effort or "xhigh")
                 and tools_key == session.tools_key)
        if not reuse:
            if not self._drop():
                raise EngineError("previous session did not shut down cleanly")
            self._session = session = Session(model, self.models[model], self.session_root,
                                              self.ready_timeout,
                                              ownership_root=self.ownership_root)
            try:
                self._conversation = Conversation(self.ownership_root, session.id, create=True)
                self._conversation.add_link(session, self.session_root, 0)
            except BaseException:
                self._drop()
                raise
        return session, reuse

    def _select_managed_session(self, model, session_id, tools_key=None):
        session = self._session
        if session is not None and (session_id == "new" or not session.managed
                                    or self._conversation.id != session_id.upper()):
            raise OwnershipError("release the active gateway session first")
        if session is not None and session.suspended:
            self._resume_suspended(session, model, tools_key)
        elif session is None:
            self._open_conversation(model, session_id, tools_key)
        elif session.model != model:
            self._switch_model(model, tools_key)
        elif session.repaired or (session.turns > 0 and session.tools_key != tools_key):
            # The model's first turn lists the client's tools: other tools mean the conversation is started over in
            # a new engine session (the whole record is rendered into it).
            self._conversation.forget_revisions()
            self._switch_model(model, tools_key)
        return self._session, self._session.turns > 0

    def _resume_suspended(self, suspended, model, tools_key):
        """Starts the engine of an open conversation again, in the same engine session when it is the same model
        and the same tools (its state is kept); otherwise the record is rendered afresh."""
        self._session = None
        try:
            if suspended.repaired:
                self._validate_replay(
                    self.models[model].get("chat_template", model), self._conversation)
                replacement = Session(
                    model, self.models[model], self.session_root, self.ready_timeout,
                    ownership_root=self.ownership_root,
                    conversation_id=self._conversation.id)
                replacement.managed = True
                self._session = replacement
                self._conversation.replace_link(
                    suspended.id, replacement, self.session_root, None)
                _discard_engine_session(self.session_root, suspended.id)
            else:
                self._start_link(model, tools_key)
        except BaseException:
            self._drop()
            raise
        session = self._session
        if session.id == suspended.id:
            session.tools_key = suspended.tools_key
            session.last_call_id = suspended.last_call_id
        if session.turns > 0 and session.tools_key != tools_key:
            self._conversation.forget_revisions()
            self._switch_model(model, tools_key)

    def _open_conversation(self, model, session_id, tools_key=None):
        cfg = self.models[model]
        path = os.path.join(os.path.expanduser(self.ownership_root), session_id.upper(),
                            "conversation.json")
        if session_id == "new" or not os.path.lexists(path):
            session = Session(model, cfg, self.session_root, self.ready_timeout,
                              session_id=None if session_id == "new" else session_id,
                              ownership_root=self.ownership_root)
            self._session = session
            try:
                self._conversation = Conversation(self.ownership_root, session.id, create=True,
                                                  complete=session_id == "new" or session.turns == 0)
                self._conversation.add_link(session, self.session_root, 0)
            except BaseException:
                self._drop()
                raise
        else:
            self._conversation = Conversation(self.ownership_root, session_id)
            try:
                self._start_link(model, tools_key)
            except BaseException:
                self._drop()
                raise
        self._session.managed = True

    def _start_link(self, model, tools_key=None):
        conversation = self._conversation
        cfg = self.models[model]
        link = conversation.matching_link(model, cfg, self.session_root, tools_key)
        if link is None:
            self._validate_replay(cfg.get("chat_template", model), conversation)
        if conversation.data["status"] != "active":
            conversation.set_status("active")
        session = Session(model, cfg, self.session_root, self.ready_timeout,
                          session_id=link["id"] if link else None,
                          ownership_root=self.ownership_root, conversation_id=conversation.id)
        self._session = session
        session.managed = True
        session.tools_key = link.get("tools_key") if link else None
        if link is None:
            conversation.add_link(session, self.session_root, None)

    def _switch_model(self, model, tools_key=None):
        cfg = self.models[model]
        if self._conversation.matching_link(model, cfg, self.session_root, tools_key) is None:
            self._validate_replay(cfg.get("chat_template", model), self._conversation)
        session, self._session = self._session, None
        try:
            clean = session.close()
        except BaseException:
            self._drop()
            raise
        if not clean:
            self._drop()
            raise OwnershipError("session did not shut down cleanly")
        try:
            self._start_link(model, tools_key)
        except BaseException:
            self._drop()
            raise

    def _drop(self):
        self._stop_idle_watch()
        session, self._session = self._session, None
        conversation, self._conversation = self._conversation, None
        try:
            clean = (session.close() if session is not None else
                     conversation is None or conversation.data["status"] == "clean")
            if conversation is not None and clean and not conversation.data["pending"]:
                conversation.set_status("clean")
            return clean
        finally:
            if conversation is not None:
                conversation.close()

    def release(self, session_id):
        with self._lock:
            if self._session is None or self._conversation.id != session_id.upper():
                raise OwnershipError("session is not active in this gateway")
            if not self._drop():
                raise OwnershipError("session did not shut down cleanly")

    def _stored_length(self, session_id):
        """The canonical messages of conversation `session_id`, from the open one or else from its record (0 when it has
        none). Called with the generation lock held."""
        if session_id is None or session_id == "new":
            return 0
        if self._conversation is not None and self._session is not None and self._conversation.id == session_id.upper():
            return len(self._conversation.data["messages"])
        path = os.path.join(os.path.expanduser(self.ownership_root), session_id.upper(), "conversation.json")
        try:
            return len(Conversation.read(path, session_id.upper())["messages"])
        except (OwnershipError, OSError):
            return 0

    def conversation_length(self):
        """The canonical messages of the open conversation, or None. Read it inside the admission of the turn that
        just ran, before the lock is let go."""
        conversation = self._conversation
        return len(conversation.data["messages"]) if conversation is not None and self._session is not None else None

    def active_conversation(self):
        """The ID of the conversation this gateway has open, or None (read without the lock, so it never waits)."""
        conversation, session = self._conversation, self._session
        return conversation.id if conversation is not None and session is not None else None

    def current(self):
        with self._lock:
            if self._session is None:
                return None
            result = {"session_id": self._conversation.id, "model": self._session.model,
                      "engine_session_id": self._session.id,
                      "title": self._conversation.data["title"],
                      "managed": self._session.managed,
                      "suspended": self._session.suspended,
                      "processes": self._session.processes.snapshot()}
            try:
                result["memory"] = resources.system_memory()
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                result["memory_error"] = str(exc)
            return result

    def process_diagnostics(self):
        with self._lock:
            return global_snapshot()

    def readiness(self, model=None):
        selected = model or (self._session.model if self._session is not None else None)
        active = self._lock.acquire(blocking=False)
        if not active:
            return self._busy_readiness(model)
        try:
            session = self._session
            loaded = session is not None and (selected is None or session.model == selected)
            suspended = loaded and session.suspended
            healthy = loaded and not suspended and self._session_processes_ready(session)
            status = "not_loaded"
            if loaded:
                status = "suspended" if suspended else "ready" if healthy else "unhealthy"
            result = {
                "ready": healthy,
                "status": status,
                "model": session.model if loaded else selected,
                "configured": selected in self.models if selected is not None else True,
            }
            return result
        finally:
            self._lock.release()

    def _busy_readiness(self, model):
        with self._metrics_lock:
            generating = self._metrics["active_generations"] == 1
        busy_model = self._session.model if self._session is not None else model
        return {
            "ready": generating,
            "status": "generating" if generating else "busy",
            "model": busy_model,
            "configured": busy_model in self.models if busy_model else False,
        }

    @staticmethod
    def _session_processes_ready(session):
        return session.backend.poll() is None and session.output.poll() is None

    def set_title(self, session_id, title):
        if not isinstance(title, str):
            raise ValueError("title must be a string")
        with self._lock:
            if (self._session is None or not self._session.managed
                    or self._conversation.id != session_id.upper()):
                raise OwnershipError("session is not active in this gateway")
            self._conversation.data["title"] = title or None
            self._conversation.save()

    def close(self):
        self._closing.set()
        with self._lock:
            self._drop()
