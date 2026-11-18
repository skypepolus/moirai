"""OpenAI-compatible HTTP gateway so local chat UIs can talk to Moirae."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .coordinator import Coordinator, EngineError

_THINK = re.compile(r"^</?think>$")


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise ValueError("only text message content is supported")
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("text content parts must contain a string")
            parts.append(text)
        return "".join(parts)
    raise ValueError("message content must be a string or an array of text parts")


def chat_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    result = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError("unsupported message role: %s" % role)
        result.append((role, message_text(message.get("content"))))
    if result[-1][0] != "user":
        raise ValueError("the last message must come from the user")
    return result


def visible(events):
    """Text pieces of a reply; keeps <think> markers so UIs can fold reasoning."""
    for event in events:
        if event[0] == "text":
            yield event[1], None
        elif event[0] == "control" and _THINK.match(event[1]):
            yield event[1], None
        elif event[0] == "end":
            yield "", event[1]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    coordinator: Coordinator = None
    default_model = None

    def log_message(self, fmt, *args):
        sys.stderr.write("moirai: " + fmt % args + "\n")

    def _headers(self, status, ctype="application/json", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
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

    def do_OPTIONS(self):
        self._headers(204, extra=[("Content-Length", "0")])
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/health", ""):
            self._json(200, {"status": "ok"})
        elif path in ("/v1/models", "/models"):
            created = int(time.time())
            self._json(200, {"object": "list", "data": [
                {"id": name, "object": "model", "created": created, "owned_by": "moirae"}
                for name in self.coordinator.models]})
        else:
            self._error(404, "not found")

    def do_POST(self):
        if self.path.split("?")[0].rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._error(404, "not found")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            messages = chat_messages(body.get("messages"))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return self._error(400, "bad request: %s" % exc)
        if "model" not in body:
            model = self.default_model
        else:
            model = body["model"]
            if not isinstance(model, str):
                return self._error(400, "model must be a string")
            if model not in self.coordinator.models:
                return self._error(404, "unknown model: " + model)
        events = visible(self.coordinator.generate(model, messages))
        if body.get("stream"):
            self._stream(model, events)
        else:
            self._complete(model, events)

    def _chunk(self, cid, model, delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    @staticmethod
    def _finish(reason):
        return "length" if reason == "ETB" else "stop"

    def _complete(self, model, events):
        text, reason = [], "ETX"
        try:
            for piece, end in events:
                text.append(piece)
                reason = end or reason
        except EngineError as exc:
            return self._error(502, str(exc))
        if reason == "CAN":
            return self._error(502, "the backend failed while generating")
        self._json(200, {
            "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                         "finish_reason": self._finish(reason)}]})

    def _stream(self, model, events):
        cid = "chatcmpl-" + uuid.uuid4().hex
        self._headers(200, "text/event-stream",
                      [("Cache-Control", "no-cache"), ("Connection", "close")])
        self.end_headers()
        self.close_connection = True
        alive = True

        def emit(obj):
            nonlocal alive
            if alive:
                try:
                    self.wfile.write(b"data: " + (obj if isinstance(obj, bytes)
                                                  else json.dumps(obj).encode()) + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    alive = False  # keep draining so the session is released

        emit(self._chunk(cid, model, {"role": "assistant", "content": ""}))
        try:
            for piece, end in events:
                if end is not None:
                    if end == "CAN":
                        emit({"error": {"message": "the backend failed while generating"}})
                    emit(self._chunk(cid, model, {}, self._finish(end)))
                elif piece:
                    emit(self._chunk(cid, model, {"content": piece}))
        except EngineError as exc:
            emit({"error": {"message": str(exc)}})
        emit(b"[DONE]")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai", description=__doc__)
    parser.add_argument("--config", required=True, help="JSON file; see moirai.example.json")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    coordinator = Coordinator(
        config["models"], config.get("session_root", "~/.moirae/session"),
        config.get("ready_timeout", 900), config.get("reply_timeout", 600))
    Handler.coordinator = coordinator
    Handler.default_model = config.get("default_model") or next(iter(config["models"]))
    host = args.host or config.get("host", "127.0.0.1")
    port = args.port or config.get("port", 8080)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print("moirai: listening on http://%s:%d/v1" % (host, port), file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        coordinator.close()
