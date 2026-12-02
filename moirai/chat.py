"""A chat client for a running gateway, with the conversation kept by the gateway.

    python -m moirai.chat [--socket PATH | --url http://127.0.0.1:8080] [--model ID] [--resume ID | --last] [--list]

It sends each message as the one new user message of a managed conversation, so the gateway holds the history, its search,
compaction, replay and wake-ups, and it reads the conversation list and a conversation's messages from the gateway. It
also shows the tool calls and wake-ups of its conversation as they happen. It needs only the Python standard library.

It talks to the gateway's native protocol (NATIVE_PROTOCOL.md) on its Unix socket, on this machine: `--socket PATH`, or
$MOIRAI_SOCKET, or without either the gateway's default socket (`$MOIRAI_PATH/run/moirai.sock`) when it is there (a gateway
serves it with `--socket`). `--url` (or $MOIRAI_URL) uses the gateway's OpenAI-style HTTP endpoints instead, which also
reaches a gateway on another machine, and is what it falls back to when there is no socket.

The conversation stays open in the gateway while the client runs (a gateway holds one at a time, and a wake-up is
delivered only into the open one); `/quit` releases it unless `--keep` is given.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import client_tools
from .native_client import GatewayError, NativeClient
from .native_wire import default_socket

MAX_FILE_BYTES = 256 * 1024
MAX_ROUNDS = 40    # calls of the model's tools in answer to one message
THINK_END = "</think>"
HELP = """Commands:
  /list [N]         the newest conversations
  /new              leave this conversation and start another
  /resume ID        go on with a conversation (a prefix of its ID will do)
  /history [N]      the last N messages of this conversation (default 10)
  /model [ID]       show the models, or switch this conversation to ID
  /title TEXT       set the conversation's title (empty TEXT clears it)
  /effort LEVEL     the reasoning effort of the next conversation: low, medium, xhigh or default
  /think on|off     let the model reason before it answers (a new conversation)
  /reasoning show|hide   show the reasoning as it comes, or only the answer
  /events on|off    show tool calls and wake-ups as they happen
  /tools            the workspace the model's tools work in, and what they may do
  /file PATH        attach a UTF-8 file to the next message
  /paste            enter a multiline message; finish with a line containing only .
  /help             this text
  /quit             release the conversation and leave (Ctrl-D too)
  //TEXT            send a message that begins with /
"""


def _printable(text):
    return "".join(ch if (ord(ch) >= 32 and not 127 <= ord(ch) <= 159) or ch in "\n\t" else "\\x%02x" % ord(ch)
                   for ch in text)


class Client:
    """The gateway's HTTP API: what a conversation needs and nothing else."""

    def __init__(self, url, token=None, timeout=900):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _open(self, method, path, body=None, timeout=None):
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        request = urllib.request.Request(self.url + path, data, headers, method=method)
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as error:
            message, body = error.reason, None
            try:
                body = json.loads(error.read())
                message = body["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            raise GatewayError(str(message), error.code, body if isinstance(body, dict) else None) from None
        except (urllib.error.URLError, OSError) as error:
            raise GatewayError("cannot reach the gateway at %s: %s" % (self.url, getattr(error, "reason", error))) from None

    def _json(self, method, path, body=None, timeout=60):
        with self._open(method, path, body, timeout=timeout) as response:
            try:
                return json.loads(response.read())
            except ValueError:
                raise GatewayError("the gateway's answer is not JSON") from None

    def models(self):
        """[{"id", "capabilities"}] for the models the gateway serves."""
        return [{"id": item["id"], "capabilities": item.get("moirai", {}).get("capabilities", {})}
                for item in self._json("GET", "/v1/models")["data"]]

    def conversations(self, limit=50):
        return self._json("GET", "/v1/moirai/conversations?limit=%d" % limit)["conversations"]

    def conversation(self, session_id):
        return self._json("GET", "/v1/moirai/conversations/" + session_id)

    def memory(self):
        """The gateway machine's {"free_percent", "level"}, or None when it reports none."""
        session = self._json("GET", "/v1/moirai/session").get("session") or {}
        return session.get("memory")

    def suspend(self, session_id):
        """Has the gateway stop the model's engine while the client runs the tools it called; the next request starts it."""
        self._json("POST", "/v1/moirai/sessions/%s/suspend" % session_id, {})

    def ask_approval(self, session_id, tool, summary, detail, can_suspend):
        """Has the gateway keep the question whether `tool` may run, for the dashboard (or anything else that reaches the
        gateway) to answer; {"id", "state", ...}."""
        return self._json("POST", "/v1/moirai/approvals", {
            "conversation": session_id, "tool": tool, "summary": summary, "detail": detail, "can_suspend": can_suspend})

    def poll_approval(self, approval_id, wait=0):
        return self._json("GET", "/v1/moirai/approvals/%s?wait=%d" % (approval_id, wait), timeout=wait + 60)

    def answer_approval(self, approval_id, decision, by="terminal"):
        """The answer of this client's own user. A gateway that was answered first says so with HTTP 409 and the
        approval as it stands; that one is returned."""
        try:
            return self._json("POST", "/v1/moirai/approvals/" + approval_id, {"decision": decision, "by": by})
        except GatewayError as error:
            if error.status != 409 or not error.body or "approval" not in error.body:
                raise
            return error.body["approval"]

    def release(self, session_id):
        self._json("POST", "/v1/moirai/sessions/%s/release" % session_id, {})

    def set_title(self, session_id, title):
        self._json("POST", "/v1/moirai/sessions/%s/title" % session_id, {"title": title})

    def send(self, model, session, text, effort=None, thinking=None, tools=None, results=None):
        """Sends `text` as the new message of conversation `session` ("new" for a new one), or, when the model called
        the client's `tools`, the `results` ([{"role": "tool", "tool_call_id", "content"}] for all its calls); yields
        what the gateway streams back: ("session", ID), ("text", words), ("calls", [{"id", "name", "arguments"}]) and
        ("finish", reason). Raises GatewayError."""
        body = {"model": model, "moirai_session_id": session, "stream": True,
                "messages": results if results is not None else [{"role": "user", "content": text}]}
        if tools:
            body["tools"] = tools
        calls = {}
        if effort:
            body["reasoning_effort"] = effort
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        with self._open("POST", "/v1/chat/completions", body) as response:
            sid = response.headers.get("X-Moirai-Session-Id")
            if sid:
                yield ("session", sid)
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if "error" in chunk:
                    raise GatewayError(chunk["error"].get("message", "the gateway failed"))
                for choice in chunk.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        yield ("text", content)
                    for part in choice.get("delta", {}).get("tool_calls") or []:
                        call = calls.setdefault(part.get("index", len(calls)), {"id": "", "name": "", "arguments": ""})
                        function = part.get("function") or {}
                        call["id"] = part.get("id") or call["id"]
                        call["name"] += function.get("name") or ""
                        call["arguments"] += function.get("arguments") or ""
                    if choice.get("finish_reason"):
                        if calls:
                            yield ("calls", [calls[index] for index in sorted(calls)])
                            calls = {}
                        yield ("finish", choice["finish_reason"])
        if calls:
            yield ("calls", [calls[index] for index in sorted(calls)])

    def follow_events(self, session_id, handle, stop):
        """Calls handle(event) for each event of conversation `session_id` until `stop` is set; reconnects after a drop."""
        while not stop.is_set():
            try:
                with self._open("GET", "/v1/moirai/events?conversation=" + session_id, timeout=60) as response:
                    kind = None
                    for raw in response:
                        if stop.is_set():
                            return
                        line = raw.decode("utf-8", "replace").rstrip("\r\n")
                        if line.startswith("event:"):
                            kind = line[6:].strip()
                        elif line.startswith("data:"):
                            try:
                                event = json.loads(line[5:].strip())
                            except ValueError:
                                continue
                            if isinstance(event, dict):
                                handle(kind or event.get("type", ""), event)
                        elif not line:
                            kind = None
            except (GatewayError, OSError, ValueError):
                pass
            stop.wait(2.0)    # a quiet connection times out and comes back; a refused one is retried


def compaction_line(event, said=None):
    """One line about a compaction's progress event, or "" when `said` (what was last shown) makes another a repeat.

    A summary being written reports itself every second; it is shown again only after a few seconds.
    """
    phase, part, parts = event.get("phase"), event.get("part", 1), event.get("parts", 1)
    if phase == "summarizing":
        if said and said[0] == phase and said[1] == part and time.monotonic() - said[2] < 5:
            return ""
        if event.get("mode") == "runs" and parts > 1:
            what = "summarizing the older messages, part %d of %d" % (part, parts)
        else:
            what = "the model is summarizing the conversation"
        if event.get("tokens"):
            what += " (%d pieces so far)" % event["tokens"]
        return "compacting: " + what
    return {"starting": "compacting: starting a new session",
            "reading": "compacting: the new session reads the summary",
            "done": "compacting: done in %.0f s" % float(event.get("seconds", 0)),
            "failed": "compacting: failed"}.get(phase, "")


class Reasoning:
    """Splits a Qwen3.8 reply into its reasoning and its answer: the reasoning ends at `</think>`."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.done = not enabled
        self.held = ""
        self.leading = enabled    # the blank lines between `</think>` and the answer are not part of it

    def _answer(self, text):
        if self.leading:
            text = text.lstrip("\n")
            self.leading = not text
        return [("answer", text)] if text else []

    def feed(self, text):
        """[("think" | "answer", text)] for a piece of the reply."""
        if self.done:
            return self._answer(text)
        self.held += text
        at = self.held.find(THINK_END)
        if at >= 0:
            think, answer = self.held[:at], self.held[at + len(THINK_END):]
            self.held, self.done = "", True
            return ([("think", think)] if think else []) + self._answer(answer)
        keep = len(THINK_END) - 1    # the end of this piece may be the start of the marker
        out, self.held = self.held[:-keep], self.held[-keep:]
        return [("think", out)] if out else []

    def flush(self):
        text, self.held = self.held, ""
        return [("think", text)] if text else []


class Chat:
    def __init__(self, client, out=None, interactive=False, color=False):
        self.client = client
        self.out = out or sys.stdout
        self.interactive = interactive
        self.color = color
        self.lock = threading.Lock()
        self.session = "new"
        self.model = None
        self.models = []
        self.effort = None
        self.thinking = None
        self.show_reasoning = True
        self.show_events = True
        self._compaction_said = None    # (phase, part, when) of the last line about a compaction
        self.attachments = []
        self.workspace = None    # the client_tools.Workspace the model's tools work in; None: no tools
        self.approval = "ask"    # "ask" the user before an edit or a command, or "yes": approve them all
        self.approved = set()    # the tools the user approved for the rest of the session
        self.approvals = "terminal"    # who answers the question whether a command or edit may run: terminal, gateway, both
        self.suspend_policy = "auto"    # whether to stop the model when it asks, while a command runs: auto, ask or never
        self.suspended = False    # the model was stopped for the calls of the round that is being run
        self.stop_events = None
        self.events_thread = None

    # ---- output ----

    def say(self, text="", end="\n", style=None):
        with self.lock:
            if style and self.color:
                text = "\033[%sm%s\033[0m" % ({"dim": "2", "warn": "33", "tool": "36", "wake": "35"}[style], text)
            self.out.write(text + end)
            self.out.flush()

    def prompt(self):
        if self.interactive:
            with self.lock:
                self.out.write("you> ")
                self.out.flush()

    # ---- events: tool calls and wake-ups of this conversation ----

    def _event(self, kind, event):
        if not self.show_events:
            return
        if kind == "tool_call":
            self.say("  [%s %s]" % (event.get("tool", "?"), _printable(str(event.get("arguments", ""))[:200])), style="tool")
        elif kind == "tool_result":
            self.say("  [%s: %s in %.1f s%s]" % (event.get("tool", "?"), "ok" if event.get("ok") else "failed",
                                                 event.get("seconds", 0),
                                                 (" " + _printable(str(event.get("result", ""))[:160])) if not event.get("ok") else ""),
                     style="tool")
        elif kind == "wakeup":
            self.say("\n%s wake-up (%s): %s" % (event.get("kind", ""), _printable(str(event.get("note", ""))),
                                               _printable(str(event.get("reply", "")))), style="wake")
            self.prompt()
        elif kind == "compaction_progress":
            line = compaction_line(event, self._compaction_said)
            if line:
                self.say("  [%s]" % line, style="dim")
                self._compaction_said = (event.get("phase"), event.get("part"), time.monotonic())
        elif kind == "suspended":
            if not self.suspended:
                self.say("  [the gateway stopped the model to free memory; your next message starts it again]", style="dim")
        elif kind == "wakeup_failed":
            self.say("\nwake-up failed: %s" % _printable(str(event.get("error", ""))), style="warn")
            self.prompt()

    def follow(self, session_id):
        self.unfollow()
        self.stop_events = threading.Event()
        self.events_thread = threading.Thread(
            target=self.client.follow_events, args=(session_id, self._event, self.stop_events), daemon=True)
        self.events_thread.start()

    def unfollow(self):
        if self.stop_events is not None:
            self.stop_events.set()
            self.stop_events = None

    # ---- conversations ----

    def start(self, model=None):
        self.models = self.client.models()
        names = [item["id"] for item in self.models]
        if not names:
            raise GatewayError("the gateway serves no model")
        if model and model not in names:
            raise GatewayError("the gateway has no model %s (it has: %s)" % (model, ", ".join(names)))
        self.model = model or self.model or names[0]

    def reasoning_on(self):
        capabilities = next((m["capabilities"] for m in self.models if m["id"] == self.model), {})
        return bool(capabilities.get("reasoning_control")) and self.thinking is not False

    def history(self, session_id, count=10):
        found = self.client.conversation(session_id)
        messages = found["messages"][-count:]
        skipped = len(found["messages"]) - len(messages)
        if skipped:
            self.say("  ... %d earlier message(s)" % skipped, style="dim")
        for message in messages:
            who = {"user": "you", "assistant": "model"}.get(message["role"], message["role"])
            self.say("%s> %s" % (who, _printable(message["content"])))
        return found

    def resume(self, prefix):
        matches = [item for item in self.client.conversations(500) if item["id"].startswith(prefix.upper())]
        if len(matches) != 1:
            raise GatewayError("%s conversation starts with %s" % ("no" if not matches else "more than one", prefix))
        self.leave()
        found = self.client.conversation(matches[0]["id"])
        self.session = found["id"]
        if found["model"] in [m["id"] for m in self.models]:
            self.model = found["model"]
        self.say("conversation %s%s, %d message(s), model %s" % (
            found["id"], " " + repr(found["title"]) if found["title"] else "", len(found["messages"]), self.model),
            style="dim")
        self.history(found["id"])
        self.follow(found["id"])

    def leave(self, keep=False):
        """Lets go of the open conversation (its record stays); with `keep` the gateway goes on holding it."""
        self.unfollow()
        if self.session != "new" and not keep:
            try:
                self.client.release(self.session)
            except GatewayError as error:
                if error.status != 409:    # 409: it is not open any more
                    self.say("could not release %s: %s" % (self.session, error), style="warn")
        self.session = "new"

    def tools_on(self):
        """The model's tools are offered when there is a workspace and the model takes the client's tools."""
        capabilities = next((m["capabilities"] for m in self.models if m["id"] == self.model), {})
        return self.workspace is not None and bool(capabilities.get("client_tools"))

    def send(self, text):
        if self.attachments:
            context = "\n\n".join("[File: %s]\n%s" % (path, content) for path, content in self.attachments)
            text = context + "\n\n" + text
        results = None
        for _ in range(MAX_ROUNDS):
            calls = self._round(text, results)
            self.attachments.clear()
            if not calls:
                return
            results = [{"role": "tool", "tool_call_id": call["id"], "content": self._run_call(call)} for call in calls]
        self.say("(stopped after %d rounds of tool calls; say go on to continue)" % MAX_ROUNDS, style="warn")
        # The last calls still need their results, or the conversation cannot go on from them.
        self._round(None, [{"role": "tool", "tool_call_id": call["id"], "content": "error: stopped by the client"}
                           for call in calls])

    def _round(self, text, results):
        """One request and its streamed reply; the calls the model made, if any. Retries while the gateway finishes an
        interrupted turn."""
        attempts = 0
        while True:
            try:
                return self._stream(text, results)
            except GatewayError as error:
                if error.status in (409, 429, 503) and "release" not in str(error) and attempts < 30:
                    attempts += 1
                    self.say("(waiting for the gateway)", style="dim")
                    time.sleep(2)
                    continue
                raise

    def _stream(self, text, results):
        reasoning = Reasoning(self.reasoning_on())
        shown = False
        last = "answer"
        calls = []
        self.suspended = False    # a request starts the model again
        try:
            for kind, value in self.client.send(self.model, self.session, text, self.effort, self.thinking,
                                                self.workspace.tools() if self.tools_on() else None, results):
                if kind == "session":
                    if value != self.session:
                        self.session = value
                        self.follow(value)
                elif kind == "text":
                    for part, words in reasoning.feed(value):
                        shown = self._write(part, words, last) or shown
                        last = part
                elif kind == "calls":
                    calls = value
            for part, words in reasoning.flush():
                shown = self._write(part, words, last) or shown
        except KeyboardInterrupt:
            self.say("\n(interrupted; the gateway finishes the turn)", style="warn")
            return []
        if calls:
            self.say("")
        else:
            self.say("" if shown else "(no reply)")
        return calls

    # ---- the model's tools, which run here ----

    def _run_call(self, call):
        name = call["name"]
        arguments = client_tools.parse_arguments(call["arguments"])
        if arguments is None:
            self.say("  [%s: the arguments are not a JSON object]" % name, style="warn")
            return "error: the arguments are not a JSON object"
        summary, detail = self.workspace.describe(name, arguments)
        self.say("  [%s]" % _printable(summary if self.workspace.needs_approval(name)
                                       else "%s %s" % (name, _printable(json.dumps(arguments))[:200])), style="tool")
        decision = self._decide(name, summary, detail) if self.workspace.needs_approval(name) else "yes"
        if decision == "no":
            self.say("  [not approved]", style="warn")
            return "error: the user did not approve this call"
        self.workspace.memory = self.memory_text
        note = ""
        if name == "run_command" and (decision == "suspend" or arguments.get("suspend") is True):
            note = self._suspend_for(arguments, chosen=decision == "suspend")
        try:
            result = self.workspace.call(name, arguments)
        except KeyboardInterrupt:
            return "error: interrupted by the user"
        if note:
            result += "\n[%s]" % note
        lines = result.splitlines()
        shown = "\n".join("    " + _printable(line)[:160] for line in lines[:12])
        self.say(shown + ("\n    ... %d more line(s)" % (len(lines) - 12) if len(lines) > 12 else ""), style="dim")
        return result

    def memory_text(self):
        try:
            memory = self.client.memory()
        except GatewayError as error:
            return "error: %s" % error
        if not memory:
            return "error: the gateway reports no memory figure"
        return "gateway memory: %s%% free (%s)" % (memory["free_percent"], memory["level"])

    def _suspend_for(self, arguments, chosen=False):
        """The model asked to be stopped while its command runs, or the user did (`chosen`): does it if the policy and
        the facts allow (the user's choice needs no policy), and returns the note that tells the model what happened."""
        if self.suspended:
            return ""
        seconds = arguments.get("timeout") if isinstance(arguments.get("timeout"), int) else client_tools.DEFAULT_TIMEOUT
        if self.session == "new":
            return "suspend declined: there is no conversation to suspend"
        if chosen:
            pass    # the user decided, whatever the memory and the length of the command
        elif self.suspend_policy == "never":
            return "suspend declined: this client does not suspend the model"
        elif seconds < client_tools.MIN_SUSPEND_SECONDS:
            return "suspend declined: a command that runs under %d s is not worth restarting the model for" % \
                client_tools.MIN_SUSPEND_SECONDS
        elif self.suspend_policy == "ask":
            if not self._yes("  stop the model while this runs? [y/N]: "):
                return "suspend declined: the user did not agree"
        else:
            try:
                memory = self.client.memory()
            except GatewayError as error:
                return "suspend declined: the gateway's memory could not be read (%s)" % error
            if not memory or memory.get("level") not in ("warning", "critical"):
                return ("suspend declined: memory is not short (%s), and suspending only pays under pressure"
                        % ("%s%% free" % memory["free_percent"] if memory else "unknown"))
        self.suspended = True    # before the request, so that the event it causes is not shown a second time
        try:
            self.client.suspend(self.session)
        except GatewayError as error:
            self.suspended = False
            return "not suspended: %s" % error
        self.say("  [the gateway stopped the model while this runs; your next message starts it again]", style="dim")
        return "the gateway stopped the model while this command ran and starts it again with this result"

    def _yes(self, question):
        if not self.interactive:
            return False
        with self.lock:
            self.out.write(question)
            self.out.flush()
        try:
            return input("").strip().lower() in ("y", "yes")
        except EOFError:
            return False

    def _decide(self, name, summary, detail):
        """"no", "yes", or "suspend" (a command, with the model stopped while it runs: the user's own choice)."""
        if self.approval == "yes" or name in self.approved:
            return "yes"
        if self.approvals != "terminal" and self.session != "new":
            return self._decide_at_the_gateway(name, summary, detail)
        if not self.interactive:
            return "no"    # standard input carries the messages: there is no one to ask
        if detail:
            self.say(_printable(detail), style="dim")
        self._prompt_approval(name)
        try:
            answer = input("").strip().lower()
        except EOFError:
            return "no"
        return self._terminal_answer(name, answer)[0]

    def _prompt_approval(self, name):
        with self.lock:
            self.out.write("  approve? [y]es / [n]o / %s[a]lways %s: " % (
                "[s]uspend the model meanwhile / " if name == "run_command" else "", name))
            self.out.flush()

    def _terminal_answer(self, name, answer):
        """(this client's decision, what to tell the gateway) for what the user typed."""
        if answer in ("a", "always"):
            self.approved.add(name)
        if answer in ("s", "suspend") and name == "run_command":
            return "suspend", "suspend"
        return ("yes", "approve") if answer in ("y", "yes", "a", "always") else ("no", "deny")

    STATES = {"approved": "yes", "suspend": "suspend"}    # any other state is a refusal

    def _decide_at_the_gateway(self, name, summary, detail):
        """The question goes to the gateway, where the dashboard can answer it; with `both` this terminal can as well,
        and the first answer wins. The wait has no limit (Ctrl-C refuses)."""
        try:
            entry = self.client.ask_approval(self.session, name, summary, detail, name == "run_command")
        except GatewayError as error:
            self.say("  [the gateway would not take the question: %s]" % _printable(str(error)), style="warn")
            if self.approvals == "both" and self.interactive:
                self.approvals = "terminal"    # the terminal alone, from now on
                return self._decide(name, summary, detail)
            return "no"
        both = self.approvals == "both" and self.interactive
        self.say("  [waiting for an answer from the dashboard%s]" % (" or here" if both else ""), style="dim")
        if both and detail:
            self.say(_printable(detail), style="dim")
        answered = {}
        stop = threading.Event()

        def poll():
            while not stop.is_set():
                try:
                    current = self.client.poll_approval(entry["id"], 20)
                except GatewayError as error:
                    answered["state"] = "gone"    # unknown, or abandoned by a gateway that was not polled
                    answered["error"] = str(error)
                    break
                if current["state"] != "pending":
                    answered["state"] = current["state"]
                    answered["by"] = current.get("by", "")
                    break
            stop.set()

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            if both:
                self._prompt_approval(name)
                while not stop.is_set():
                    if select.select([sys.stdin], [], [], 0.25)[0]:
                        decision, wire = self._terminal_answer(name, input("").strip().lower())
                        current = self.client.answer_approval(entry["id"], wire)    # the first answer wins
                        stop.set()
                        return self.STATES.get(current["state"], "no") if current["state"] != "pending" else decision
                self.say("\n  [answered in the dashboard: %s]" % answered.get("state", "?"), style="dim")
            else:
                thread.join()
        except (KeyboardInterrupt, EOFError):
            stop.set()
            try:
                self.client.answer_approval(entry["id"], "withdraw")
            except GatewayError:
                pass
            return "no"
        except GatewayError as error:
            stop.set()
            self.say("  [the gateway failed: %s]" % _printable(str(error)), style="warn")
            return "no"
        if answered.get("state") == "gone":
            self.say("  [the gateway has forgotten the question: %s]" % _printable(answered.get("error", "")),
                     style="warn")
        return self.STATES.get(answered.get("state"), "no")

    def show_tools(self):
        if self.workspace is None:
            self.say("no tools: start the client with --workspace DIR to give the model its tools", style="warn")
            return
        self.say("workspace %s; tools: %s; %s" % (
            self.workspace.root, ", ".join(sorted(tool["function"]["name"] for tool in self.workspace.tools())),
            "edits and commands are approved" if self.approval == "yes" else
            "edits and commands need your approval" if self.interactive else
            "edits and commands are refused (no one to ask; use --yes)"))
        if not self.tools_on():
            self.say("the model %s does not take them in a conversation" % self.model, style="warn")

    def _write(self, part, words, last):
        if part == "think" and not self.show_reasoning:
            return False
        if part == "answer" and last == "think" and self.show_reasoning:
            self.say("")
        self.say(_printable(words), end="", style="dim" if part == "think" else None)
        return True

    # ---- commands ----

    def command(self, line):
        """Runs a /command line; returns False to quit."""
        word, _, rest = line.partition(" ")
        rest = rest.strip()
        try:
            if word == "/quit":
                return False
            if word == "/help":
                self.say(HELP, end="")
            elif word == "/list":
                self.list(int(rest) if rest.isdigit() else 20)
            elif word == "/new":
                self.leave()
                self.say("new conversation")
            elif word == "/resume":
                self.resume(rest) if rest else self.say("/resume ID", style="warn")
            elif word == "/history":
                if self.session == "new":
                    self.say("nothing yet")
                else:
                    self.history(self.session, int(rest) if rest.isdigit() else 10)
            elif word == "/model":
                self.switch_model(rest)
            elif word == "/title":
                if self.session == "new":
                    self.say("send a message first: a conversation has to exist to have a title", style="warn")
                else:
                    self.client.set_title(self.session, rest)
                    self.say("title %s" % ("set" if rest else "cleared"))
            elif word == "/effort":
                self.effort = None if rest in ("", "default") else rest
                self.say("reasoning effort: %s (a new conversation takes it)" % (self.effort or "the model's default"))
            elif word == "/think":
                self.thinking = {"on": True, "off": False}.get(rest)
                self.say("reasoning: %s (a new conversation takes it)" % (rest if rest in ("on", "off") else "the model's default"))
            elif word == "/reasoning":
                self.show_reasoning = rest != "hide"
                self.say("reasoning is %s" % ("shown" if self.show_reasoning else "hidden"))
            elif word == "/events":
                self.show_events = rest != "off"
                self.say("events are %s" % ("shown" if self.show_events else "hidden"))
            elif word == "/tools":
                self.show_tools()
            elif word == "/file":
                self.attach(rest)
            elif word == "/paste":
                self.paste()
            else:
                self.say("unknown command; /help lists them", style="warn")
        except (GatewayError, ValueError, OSError) as error:
            self.say("! %s" % _printable(str(error)), style="warn")
        return True

    def list(self, limit):
        for item in self.client.conversations(limit):
            self.say("%s  %-3s %3d msg  %-24s %s%s" % (
                item["id"], "open" if item["active"] else "", item["messages"], item["model"][:24],
                _printable(item["title"]), "" if item["status"] == "clean" else "  [%s]" % item["status"]))

    def switch_model(self, name):
        if not name:
            for item in self.models:
                self.say("%s%s" % (item["id"], "  (current)" if item["id"] == self.model else ""))
            return
        if name not in [item["id"] for item in self.models]:
            raise GatewayError("the gateway has no model %s" % name)
        self.model = name    # the next message carries it; the gateway switches the conversation (replaying it)
        self.say("model: %s" % name)

    def attach(self, path):
        content = Path(path).expanduser().read_bytes()[:MAX_FILE_BYTES + 1]
        if len(content) > MAX_FILE_BYTES:
            raise ValueError("file exceeds the 256 KiB attachment limit")
        self.attachments.append((path, content.decode("utf-8")))
        self.say("attached %s" % path)

    def paste(self):
        self.say("Enter text; finish with a line containing only .")
        lines = []
        for line in self.lines:
            if line.rstrip("\n") == ".":
                break
            lines.append(line.rstrip("\n"))
        if lines:
            self.send("\n".join(lines))

    # ---- the loop ----

    def run(self, lines, keep=False):
        self.lines = iter(lines)
        self.prompt()
        try:
            for raw in self.lines:
                line = raw.rstrip("\n")
                if not line.strip():
                    self.prompt()
                    continue
                if line.startswith("//"):
                    line = line[1:]
                elif line.startswith("/"):
                    if not self.command(line):
                        break
                    self.prompt()
                    continue
                try:
                    self.send(line)
                except GatewayError as error:
                    self.say("! %s" % _printable(str(error)), style="warn")
                self.prompt()
        except KeyboardInterrupt:
            self.say("")
        finally:
            self.leave(keep)


def _lines(interactive):
    if not interactive:
        yield from sys.stdin
        return
    while True:
        try:
            yield input("") + "\n"
        except EOFError:
            return


def choose_client(args, token=None):
    """The client for the gateway the options name: a socket, an HTTP address, or the default socket if it exists, else
    the default address."""
    path = args.socket or (None if args.url else os.environ.get("MOIRAI_SOCKET"))
    if path is None and not args.url and not os.environ.get("MOIRAI_URL"):
        default = default_socket()
        if os.path.exists(default):
            path = default
    if path is not None:
        return NativeClient(os.path.expanduser(path))
    return Client(args.url or os.environ.get("MOIRAI_URL", "http://127.0.0.1:8080"), token)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai.chat", description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--socket", metavar="PATH", help="the gateway's native socket (default $MOIRAI_SOCKET, else the "
                       "gateway's default socket when it exists)")
    where.add_argument("--url", help="the gateway's HTTP address instead (default $MOIRAI_URL, else "
                       "http://127.0.0.1:8080 when there is no socket)")
    parser.add_argument("--token-env", metavar="VAR", help="the environment variable that holds the gateway's bearer token")
    parser.add_argument("--model", help="the model of a new conversation (default: the gateway's first)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", metavar="ID", help="go on with a conversation (a prefix of its ID will do)")
    group.add_argument("--last", action="store_true", help="go on with the newest conversation")
    parser.add_argument("--list", action="store_true", help="list the newest conversations and exit")
    parser.add_argument("--keep", action="store_true", help="leave the conversation open in the gateway on exit")
    parser.add_argument("--effort", choices=("low", "medium", "xhigh"), help="the reasoning effort (Qwen3.8)")
    parser.add_argument("--no-think", action="store_true", help="no reasoning before the answer (Qwen3.8)")
    parser.add_argument("--hide-reasoning", action="store_true", help="show only the answer")
    parser.add_argument("--workspace", metavar="DIR", help="give the model tools (read_file, search, edit_file, "
                        "run_command) that run here, in DIR, and not on the gateway (Qwen, Granite-H and RWKV-7 models)")
    parser.add_argument("--read-only", action="store_true", help="with --workspace: only the tools that read")
    parser.add_argument("--suspend", choices=("auto", "ask", "never"), default="auto",
                        help="with --workspace: when the model asks for itself to be stopped while a long command runs, "
                        "do it under memory pressure (auto, the default), ask you, or never")
    parser.add_argument("--approvals", choices=("terminal", "gateway", "both"), default="terminal",
                        help="with --workspace: who answers whether a command or edit may run: this terminal (the "
                        "default), the gateway (the dashboard, or anything that reaches it, answers), or both (the "
                        "first answer wins)")
    parser.add_argument("--yes", action="store_true", help="with --workspace: approve every edit and command "
                        "(without it, an edit or command is asked about, or refused when input is not a terminal)")
    parser.add_argument("--no-events", action="store_true", help="do not show tool calls and wake-ups")
    args = parser.parse_args(argv)
    token = os.environ.get(args.token_env) if args.token_env else None
    if args.token_env and not token:
        print("moirai.chat: $%s is not set" % args.token_env, file=sys.stderr)
        return 2
    interactive = sys.stdin.isatty()
    chat = Chat(choose_client(args, token), interactive=interactive,
                color=sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    chat.effort, chat.thinking = args.effort, False if args.no_think else None
    chat.show_reasoning, chat.show_events = not args.hide_reasoning, not args.no_events
    chat.approval = "yes" if args.yes else "ask"
    chat.suspend_policy = args.suspend
    chat.approvals = args.approvals
    try:
        if args.workspace:
            chat.workspace = client_tools.Workspace(args.workspace, read_only=args.read_only)
        chat.start(args.model)
        if args.list:
            chat.list(50)
            return 0
        chat.say("gateway %s, model %s. /help lists the commands." % (chat.client.url, chat.model), style="dim")
        target = args.resume
        if args.last:
            newest = chat.client.conversations(1)
            if not newest:
                raise GatewayError("there is no conversation to go on with")
            target = newest[0]["id"]
        if target:
            chat.resume(target)
    except (GatewayError, client_tools.ToolError) as error:
        print("moirai.chat: %s" % error, file=sys.stderr)
        return 1
    chat.run(_lines(interactive), keep=args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
