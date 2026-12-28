"""`moirai-chat`'s client for the gateway's native protocol (NATIVE_PROTOCOL.md), on the gateway's Unix socket.

It has the methods of `chat.Client` (the HTTP client) and the same results, so that the chat does not know which it uses:
`send` yields streamed reasoning and reply text (the transition to answer text ends reasoning), calls and a finish reason;
approval calls keep the one connection of an `approval.request` that the poll reads from; events are `events.subscribe`.
"""
from __future__ import annotations

import json
import threading

from .native_wire import BadRequest, Exchange, Gateway, Unavailable

# What a client that keyed on HTTP statuses (the chat retries 409, 429 and 503) sees for each code.
STATUS = {"invalid_request": 400, "unsupported": 400, "context_length_exceeded": 400, "not_found": 404,
          "conversation_busy": 409, "conflict": 409, "queue_full": 429, "busy": 503, "shutting_down": 503,
          "invalid_tool_output": 422, "engine_failed": 502}


class GatewayError(Exception):
    """A refusal or failure of the gateway, with the HTTP status the same one has (`status`) and the body of its answer."""

    def __init__(self, message, status=None, body=None):
        super().__init__(message)
        self.status = status
        self.body = body


def _error(error, **extra):
    error = error if isinstance(error, dict) else {}
    return GatewayError(str(error.get("message") or "the gateway failed"), STATUS.get(error.get("code")),
                       dict({"error": error}, **extra) if error else None)


def _native_tools(tools):
    """The OpenAI `tools` of the chat as native definitions."""
    result = []
    for tool in tools or []:
        function = tool["function"]
        entry = {"name": function["name"], "parameters": function.get("parameters", {})}
        if "description" in function:
            entry["description"] = function["description"]
        result.append(entry)
    return result


class NativeClient:
    def __init__(self, path, timeout=900):
        self.path = path
        self.url = "socket " + path    # what the chat shows
        self.timeout = timeout
        self.gateway = Gateway(path)
        self._approvals = {}
        self._lock = threading.Lock()

    # ---- plumbing ----

    def _unary(self, op, _timeout=60, **fields):
        try:
            reply = self.gateway.unary(
                dict({"op": op}, **fields), timeout=_timeout)
        except Unavailable as error:
            raise GatewayError("cannot reach the gateway at %s: %s" % (self.path, error)) from None
        except BadRequest as error:
            raise GatewayError(str(error), 400) from None
        if not reply.get("ok"):
            raise _error(reply.get("error"), **({"approval": reply["error"]["approval"]}
                                                if isinstance(reply.get("error"), dict) and "approval" in reply["error"]
                                                else {}))
        return reply

    def _open(self, request):
        try:
            return self.gateway.turn(request) if request.get("op") == "turn" else Exchange(
                self.path, dict({"v": 1}, **request))
        except (Unavailable, BadRequest) as error:
            raise GatewayError("cannot reach the gateway at %s: %s" % (self.path, error)) from None

    @staticmethod
    def _next(exchange):
        try:
            frame = exchange.frame()
        except Unavailable as error:
            raise GatewayError(str(error)) from None
        if frame is None:
            raise GatewayError("the gateway closed the connection")
        return frame

    # ---- what a conversation needs ----

    def models(self):
        return [{"id": item["id"], "capabilities": item.get("capabilities", {})}
                for item in self._unary("models")["models"]]

    def conversations(self, limit=50):
        return self._unary("conversation.list", limit=limit)["conversations"]

    def conversation(self, session_id):
        found = self._unary("conversation.get", id=session_id)
        return {key: value for key, value in found.items() if key != "ok"}

    def memory(self):
        return (self._unary("session.current").get("session") or {}).get("memory")

    def suspend(self, session_id):
        self._unary("conversation.suspend", id=session_id)

    def compact(self, session_id):
        return self._unary("conversation.compact", id=session_id).get("status", "compacted")

    def fork(self, session_id):
        return {key: value for key, value in self._unary(
            "conversation.fork", id=session_id, _timeout=1300).items()
            if key != "ok"}

    def release(self, session_id):
        self._unary("conversation.release", id=session_id)

    def set_title(self, session_id, title):
        self._unary("conversation.title", id=session_id, title=title)

    # ---- approvals: the connection of the request stays open until it is decided ----

    def ask_approval(self, session_id, tool, summary, detail, can_suspend):
        request = {"op": "approval.request", "conversation": session_id, "tool": tool, "summary": summary,
                   "can_suspend": can_suspend}
        if detail:
            request["detail"] = detail
        exchange = self._open(request)
        try:
            frame = self._next(exchange)
        except GatewayError:
            exchange.close()
            raise
        if frame.get("event") != "pending":
            exchange.close()
            raise _error(frame.get("error"))
        entry = frame["approval"]
        with self._lock:
            self._approvals[entry["id"]] = exchange
        return entry

    def poll_approval(self, approval_id, wait=0):
        """The approval as it stands after up to `wait` seconds of waiting for its answer."""
        with self._lock:
            exchange = self._approvals.get(approval_id)
        if exchange is None:
            for entry in self._unary("approval.list")["approvals"]:
                if entry["id"] == approval_id:
                    return entry
            raise GatewayError("no approval %s" % approval_id, 404)
        if not exchange.wait(wait):
            return {"id": approval_id, "state": "pending"}
        frame = self._next(exchange)
        if frame.get("event") == "error":
            self._forget(approval_id)
            raise _error(frame.get("error"))
        if frame.get("event") == "decided":
            self._forget(approval_id)
            return frame["approval"]
        return frame.get("approval") or {"id": approval_id, "state": "pending"}

    def _forget(self, approval_id):
        with self._lock:
            exchange = self._approvals.pop(approval_id, None)
        if exchange:
            exchange.close()

    def answer_approval(self, approval_id, decision, by="terminal"):
        """The answer of this client's own user. One that came second is answered with the approval as it stands."""
        try:
            return self._unary("approval.decide", id=approval_id, decision=decision, by=by)["approval"]
        except GatewayError as error:
            if error.status != 409 or not error.body or "approval" not in error.body:
                raise
            return error.body["approval"]

    # ---- a turn ----

    def send(self, model, session, text, effort=None, thinking=None, tools=None, results=None):
        """Sends `text` as the new message of conversation `session` ("new" for a new one), or the `results` of the calls
        the model made ([{"role": "tool", "tool_call_id", "content"}]); yields ("session", ID), ("reasoning", words),
        ("text", words), ("calls", [{"id", "name", "arguments"}]) and ("finish", reason). Raises GatewayError."""
        entry = ({"role": "tool_results", "results": [{"call": item["tool_call_id"], "content": item["content"]}
                                                      for item in results]}
                 if results is not None else {"role": "user", "content": text})
        request = {"op": "turn", "model": model, "conversation": session, "input": entry}
        if tools:
            request["tools"] = _native_tools(tools)
        if effort:
            request["effort"] = effort
        if thinking is not None:
            request["thinking"] = bool(thinking)
        exchange = self._open(request)
        calls, reasoning = [], False
        try:
            while True:
                frame = self._next(exchange)
                event = frame.get("event")
                if event == "started":
                    yield ("session", frame["conversation"])
                elif event == "reasoning":
                    reasoning = True
                    yield ("reasoning", frame["text"])
                elif event == "text":
                    if frame["text"]:
                        yield ("text", ("</think>\n\n" if reasoning else "") + frame["text"])
                        reasoning = False
                elif event == "warning":
                    yield ("text", "\n[Memory warning: %s]\n" % frame["message"])
                elif event == "progress":
                    yield ("progress", frame)
                elif event == "tool_call":
                    calls.append({"id": frame["id"], "name": frame["name"],
                                  "arguments": json.dumps(frame["arguments"], ensure_ascii=True)})
                elif event == "end":
                    if calls:
                        yield ("calls", calls)
                    yield ("finish", frame["finish"])
                    return
                elif event == "error":
                    raise _error(frame.get("error"))
        finally:
            exchange.close()

    # ---- events ----

    def follow_events(self, session_id, handle, stop):
        """Calls handle(event name, event) for each event of conversation `session_id` until `stop` is set; reconnects
        after a drop."""
        while not stop.is_set():
            try:
                exchange = self._open({"op": "events.subscribe", "conversation": session_id})
            except GatewayError:
                stop.wait(2.0)
                continue
            try:
                while not stop.is_set():
                    if not exchange.wait(1.0):
                        continue
                    frame = exchange.frame()
                    if frame is None or frame.get("event") == "error":
                        break
                    if frame.get("event") == "gateway":
                        handle(frame.get("type", ""), frame)
            except Unavailable:
                pass
            finally:
                exchange.close()
            stop.wait(2.0)
