"""Runs Moirae sessions and turns user messages into streamed replies."""
from __future__ import annotations

import os
import select
import subprocess
import sys
import threading
import time

from . import wire
from .chat_templates import CATALOG, render as render_chat_template, render_chatml_segments


class EngineError(RuntimeError):
    pass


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


def _frame_prompt(template, messages, reuse):
    if reuse:
        return wire.encode_message(messages[-1][1]), False
    segments = render_chatml_segments(template, messages)
    if segments is not None:
        return wire.encode_segments(segments), True
    prompt = _format_messages(template, messages)
    return wire.encode_message(prompt), render_chat_template(template, messages) is not None


def _expand(cmd):
    if isinstance(cmd, str):
        cmd = [cmd]
    return [os.path.expanduser(part) for part in cmd]


class Session:
    def __init__(self, model, cfg, session_root, ready_timeout):
        self.model = model
        self.cfg = cfg
        self.messages = []
        self.output = None
        self.backend = None
        out = subprocess.run(_expand(cfg["session_create"]), capture_output=True, text=True)
        self.id = out.stdout.strip()
        if out.returncode != 0 or not self.id:
            raise EngineError("session_create failed: " + out.stderr.strip())
        try:
            self._start(os.path.join(os.path.expanduser(session_root), self.id), ready_timeout)
        except BaseException:
            self.close()
            raise

    def _start(self, directory, ready_timeout):
        sid = ["--session-id", self.id]
        self.output = subprocess.Popen(
            _expand(self.cfg["output_frontend"]) + sid + ["--stream", "--no-color"],
            stdout=subprocess.PIPE)
        self.backend = subprocess.Popen(_expand(self.cfg["backend"]) + sid)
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

    def send(self, message, raw=False):
        args = _expand(self.cfg["input_frontend"]) + ["--session-id", self.id]
        if raw:
            args.append("--raw")
        for _ in range(200):
            run = subprocess.run(args, input=message, capture_output=True)
            reply = run.stdout[:1]
            if reply == bytes([wire.ACK]):
                return
            if reply == bytes([wire.NAK]):
                time.sleep(0.05)
                continue
            raise EngineError("prompt rejected: " + run.stderr.decode("utf-8", "replace").strip())
        raise EngineError("session stayed busy")

    def events(self, reply_timeout):
        parser = wire.ReplyParser()
        fd = self.output.stdout.fileno()
        while True:
            if not select.select([fd], [], [], reply_timeout)[0]:
                raise EngineError("timed out waiting for the reply")
            data = os.read(fd, 4096)
            if not data:
                raise EngineError("output frontend stopped before the reply ended")
            for event in parser.feed(data):
                if event[0] in ("text", "control"):
                    yield event
                elif event[0] == "end":
                    yield event
                    return

    def close(self):
        shutdown = self.cfg.get("shutdown")
        if shutdown and self.id:
            subprocess.run(_expand(shutdown) + ["--session-id", self.id], capture_output=True)
        for proc in (self.backend, self.output):
            if proc is None:
                continue
            try:
                proc.wait(timeout=30 if shutdown else 0.1)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if self.output is not None and self.output.stdout:
            self.output.stdout.close()


class Coordinator:
    """Keeps one live session and reuses it while a conversation continues.

    The engine holds its prompt and reply history. An exact transcript extension
    sends only its new user message; a changed or restarted transcript starts a
    new session with the role-labeled history serialized as user text.
    """

    def __init__(self, models, session_root="~/.moirae/session", ready_timeout=900,
                 reply_timeout=600):
        for model, config in models.items():
            if "chat_template" in config:
                template = config["chat_template"]
                if not isinstance(template, str) or template not in CATALOG:
                    raise ValueError("invalid chat_template for model %s: %r" % (model, template))
        self.models = models
        self.session_root = session_root
        self.ready_timeout = ready_timeout
        self.reply_timeout = reply_timeout
        self._lock = threading.Lock()
        self._session = None

    def generate(self, model, messages):
        """Yields ("text", s) / ("control", name) events, then ("end", reason)."""
        if model not in self.models:
            raise EngineError("unknown model: " + model)
        if not messages or messages[-1][0] != "user":
            raise EngineError("no user message")
        with self._lock:
            session = self._session
            reuse = (session is not None and session.model == model
                     and len(messages) == len(session.messages) + 1
                     and messages[:-1] == session.messages)
            if not reuse:
                self._drop()
                self._session = session = Session(model, self.models[model], self.session_root,
                                                  self.ready_timeout)
            template = self.models[model].get("chat_template", model)
            message, raw_template = _frame_prompt(template, messages, reuse)
            assistant = []
            reason = None
            try:
                session.send(message, raw=raw_template)
                for event in session.events(self.reply_timeout):
                    if event[0] == "text":
                        assistant.append(event[1])
                    elif event[0] == "control" and event[1] in ("think", "/think"):
                        assistant.append("<%s>" % event[1])
                    elif event[0] == "end":
                        reason = event[1]
                    yield event
            except BaseException:
                self._drop()
                raise
            if reason == "CAN":
                self._drop()
            else:
                session.messages = list(messages) + [("assistant", "".join(assistant))]

    def _drop(self):
        session, self._session = self._session, None
        if session is not None:
            session.close()

    def close(self):
        with self._lock:
            self._drop()
