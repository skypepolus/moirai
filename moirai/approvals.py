"""Approvals a client asks the gateway to relay: a client that runs the model's tools (moirai-chat) can have the
dashboard, or anything else that reaches the gateway, approve or deny a command or an edit before it runs.

The client opts in (`--approvals gateway`); the gateway only keeps the question and the answer in memory:

    POST /v1/moirai/approvals              {"conversation", "tool", "summary", "detail", "can_suspend"}  ->  {"id", ...}
    GET  /v1/moirai/approvals              the pending ones
    GET  /v1/moirai/approvals/<id>?wait=S  the approval, after up to S seconds (at most 30) of waiting for an answer
    POST /v1/moirai/approvals/<id>         {"decision": "approve" | "deny" | "suspend" | "withdraw", "by": "..."}

"suspend" approves and has the model stopped while the command runs; "withdraw" is the client taking the question back
because it was answered somewhere else (its terminal). A decision is final: the first one wins. The client polls; one
that has not asked for 60 seconds is gone, and its question with it. The events stream carries `approval_request` and
`approval_decided`. tests/test_approvals.py runs the same against the C gateway (src/approvals.c).
"""
from __future__ import annotations

import os
import secrets
import threading
import time

MAX_PENDING = 64
SUMMARY_BYTES = 2000
DETAIL_BYTES = 8000
TOOL_BYTES = 64
ABANDON_SECONDS = 60.0
KEEP_SECONDS = 60.0    # an answered approval stays this long, for the poll that reads it
MAX_WAIT = 30.0
STATES = {"approve": "approved", "deny": "denied", "suspend": "suspend", "withdraw": "withdrawn"}


class ApprovalError(Exception):
    """`status` is the HTTP status the gateway answers with."""

    def __init__(self, status, message, entry=None):
        super().__init__(message)
        self.status = status
        self.entry = entry


def _clip(text, limit):
    data = text.encode("utf-8")
    return text if len(data) <= limit else data[:limit].decode("utf-8", "ignore")


class ApprovalRegistry:
    def __init__(self, publish=None, clock=time.monotonic):
        self._publish = publish or (lambda event: None)
        self._clock = clock
        # MOIRAI_APPROVAL_ABANDON_SECONDS is a test hook (the C gateway reads it too)
        self._abandon = float(os.environ.get("MOIRAI_APPROVAL_ABANDON_SECONDS") or ABANDON_SECONDS)
        self._condition = threading.Condition()
        self._entries = {}

    @staticmethod
    def _public(entry):
        return {key: entry[key] for key in ("id", "conversation", "tool", "summary", "detail", "can_suspend", "state",
                                            "by")}

    def _expire(self):
        now = self._clock()
        for key, entry in list(self._entries.items()):
            if entry["state"] == "pending" and now - entry["polled"] > self._abandon:
                entry["state"], entry["by"], entry["decided"] = "abandoned", "", now
                self._publish({"type": "approval_decided", "conversation": entry["conversation"], "approval": key,
                               "state": "abandoned", "by": ""})
            if entry["state"] != "pending" and now - entry["decided"] > KEEP_SECONDS:
                del self._entries[key]

    def request(self, conversation, tool, summary, detail="", can_suspend=False):
        for value, name in ((conversation, "conversation"), (tool, "tool"), (summary, "summary"), (detail, "detail")):
            if not isinstance(value, str):
                raise ApprovalError(400, "%s must be a string" % name)
        if (len(conversation) != 16 or any(ch not in "0123456789abcdefABCDEF" for ch in conversation)
                or not tool or len(tool.encode("utf-8")) > TOOL_BYTES or not summary.strip()):
            raise ApprovalError(400, "an approval needs a 16-digit conversation, a tool of at most %d bytes and a "
                                     "summary" % TOOL_BYTES)
        with self._condition:
            self._expire()
            if sum(1 for entry in self._entries.values() if entry["state"] == "pending") >= MAX_PENDING:
                raise ApprovalError(429, "too many approvals are waiting")
            key = secrets.token_hex(8).upper()
            entry = {"id": key, "conversation": conversation.upper(), "tool": tool,
                     "summary": _clip(summary, SUMMARY_BYTES), "detail": _clip(detail, DETAIL_BYTES),
                     "can_suspend": bool(can_suspend), "state": "pending", "by": "", "polled": self._clock(),
                     "decided": 0.0}
            self._entries[key] = entry
            public = self._public(entry)
        self._publish(dict(public, type="approval_request", approval=key))
        return public

    def pending(self):
        with self._condition:
            self._expire()
            return [self._public(entry) for entry in self._entries.values() if entry["state"] == "pending"]

    def get(self, key, wait=0.0):
        """The approval, once it is answered or after `wait` seconds (a pending one counts as polled)."""
        deadline = self._clock() + min(max(wait, 0.0), MAX_WAIT)
        with self._condition:
            while True:
                self._expire()
                entry = self._entries.get(key.upper())
                if entry is None:
                    raise ApprovalError(404, "no such approval (it was answered long ago, or abandoned)")
                if entry["state"] == "pending":
                    entry["polled"] = self._clock()
                remaining = deadline - self._clock()
                if entry["state"] != "pending" or remaining <= 0:
                    return self._public(entry)
                self._condition.wait(min(remaining, 1.0))

    def decide(self, key, decision, by=""):
        if decision not in STATES:
            raise ApprovalError(400, "decision must be approve, deny, suspend or withdraw")
        if not isinstance(by, str):
            raise ApprovalError(400, "by must be a string")
        with self._condition:
            self._expire()
            entry = self._entries.get(key.upper())
            if entry is None:
                raise ApprovalError(404, "no such approval (it was answered long ago, or abandoned)")
            if entry["state"] != "pending":
                raise ApprovalError(409, "already %s" % entry["state"], self._public(entry))
            if decision == "suspend" and not entry["can_suspend"]:
                raise ApprovalError(400, "this call cannot be approved with the model suspended")
            entry["state"], entry["by"], entry["decided"] = STATES[decision], _clip(by, 64), self._clock()
            public = self._public(entry)
            self._condition.notify_all()
        self._publish({"type": "approval_decided", "conversation": public["conversation"], "approval": public["id"],
                       "state": public["state"], "by": public["by"]})
        return public
