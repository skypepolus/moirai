"""A chat client for a running gateway, with the conversation kept by the gateway.

    python -m moirai.chat [--home ABSOLUTE_PATH | --socket PATH] [--model ID] [--resume ID | --last] [--list]

It sends each message as the one new user message of a managed conversation, so the gateway holds the history, its search,
compaction, replay and wake-ups, and it reads the conversation list and a conversation's messages from the gateway. It
also shows the tool calls and wake-ups of its conversation as they happen. It needs only the Python standard library.

It talks to the gateway's native protocol (NATIVE_PROTOCOL.md) on its Unix socket, on this machine: `--socket PATH`,
`--home PATH/.moirai`, `$MOIRAI_SOCKET`, or without either the gateway's default socket
(`$MOIRAI_PATH/run/moirai.sock`, otherwise `~/.moirai/run/moirai.sock`) when it is there. Unlike the rest of the suite,
the chat client does not read `$MYTH_OF_ER_HOME`; an explicit `--home` keeps test trees predictable. There is no HTTP
mode: a gateway has no HTTP endpoints, and the OpenAI proxy is for other clients.

The conversation stays open in the gateway while the client runs (a gateway holds one at a time, and a wake-up is
delivered only into the open one); `/quit` releases it unless `--keep` is given.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import client_tools
from .native_client import GatewayError, NativeClient
from .native_wire import default_socket

MAX_FILE_BYTES = 256 * 1024
MAX_ROUNDS = 256    # calls of the model's tools in answer to one message
MAX_WORKSPACE_STATE_BYTES = 16 * 1024
THINK_START, THINK_END = "<think>", "</think>"
HELP = """Commands:
  /list [N]         the newest conversations
  /new              leave this conversation and start another
  /resume ID        go on with a conversation and restore its remembered workspace
  /fork             make an independent copy and continue in it
  /compact          summarize older messages and replace the active model context
  /history [N]      the last N messages of this conversation (default 10)
  /model [ID]       show the models, or switch this conversation to ID
  /title TEXT       set the conversation's title (empty TEXT clears it)
  /effort LEVEL     the reasoning effort of the next conversation: low, medium, xhigh or default
  /think on|off     let the model reason before it answers (a new conversation)
  /reasoning show|hide   show reasoning or only the answer, including in history
  /events on|off    show tool calls and wake-ups as they happen
  /tools            the workspace the model's tools work in, and what they may do
  /file PATH        attach a UTF-8 file to the next message
  /paste            enter a multiline message; finish with a line containing only .
  /help             this text
  /quit             release the conversation and leave (Ctrl-D too)
  //TEXT            send a message that begins with /
"""


def replay_line(event):
    """Show sub-percent steps on long replays without rounding up to completion."""
    if event.get("kind") not in ("replay", "prefill"):
        return ""
    current, total = event.get("current"), event.get("total")
    if not isinstance(current, int) or not isinstance(total, int) or total <= 0 or not 0 <= current <= total:
        return ""
    digits = 3 if total >= 10000 else 1
    scale = 10 ** digits
    percent = current * 100 * scale // total
    label = "replaying" if event["kind"] == "replay" else "prefilling"
    return f"{label} {current:,}/{total:,} tokens ({percent // scale}.{percent % scale:0{digits}d}%)"


def _printable(text):
    return "".join(ch if (ord(ch) >= 32 and not 127 <= ord(ch) <= 159) or ch in "\n\t" else "\\x%02x" % ord(ch)
                   for ch in text)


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


def _saved_marker(text, marker, at=0):
    while True:
        cut = text.find(marker, at)
        if cut <= at or text[cut - 1] not in "`'\"":
            return cut
        at = cut + len(marker)
        if marker == THINK_END and not text.startswith(text[cut - 1], at):
            return cut


def saved_reply(text):
    """Recover assistant channels from saved text, not the current model's settings."""
    explicit = text.startswith(THINK_START)
    if not explicit:
        # A prompt-open reply has only a closing marker. Leave inline examples alone.
        close = _saved_marker(text, THINK_END)
        if close < 0 or THINK_START in text[:close]:
            yield "text", text
            return
    at = len(THINK_START) if explicit else 0
    thinking = True
    while at < len(text):
        marker = THINK_END if thinking else THINK_START
        cut = _saved_marker(text, marker, at) if thinking or explicit else -1
        words = text[at:] if cut < 0 else text[at:cut]
        if words:
            yield ("reasoning" if thinking else "text"), words
        if cut < 0:
            break
        at = cut + len(marker)
        if thinking:
            while at < len(text) and text[at] == "\n":
                at += 1
        thinking = not thinking


class Chat:
    def __init__(self, client, out=None, interactive=False, color=False, state_root=None):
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
        self.tool_rounds = MAX_ROUNDS
        self._compaction_said = None    # (phase, part, when) of the last line about a compaction
        self._compaction_channel = None
        self.attachments = []
        self.workspace = None    # the client_tools.Workspace the model's tools work in; None: no tools
        self.state_root = Path(state_root).resolve() if state_root else None
        self.start_directory = Path.cwd()
        self.workspace_override = False
        self.workspace_disabled = False
        self.read_only_override = False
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
                text = "\033[%sm%s\033[0m" % (
                    {"dim": "2", "reasoning": "90", "warn": "33", "tool": "36", "wake": "35"}[style], text)
            self.out.write(text + end)
            self.out.flush()

    def prompt(self):
        if self.interactive:
            with self.lock:
                self.out.write("you> ")
                self.out.flush()

    # ---- events: tool calls and wake-ups of this conversation ----

    def _event(self, kind, event):
        if kind in ("reasoning", "text") and event.get("purpose") == "compaction":
            if kind == "reasoning" and not self.show_reasoning:
                return
            if self._compaction_channel != kind:
                if self._compaction_channel is not None:
                    self.say()
                self.say("  [compacting: %s]" % (
                    "reasoning" if kind == "reasoning" else "summary"), style="dim")
                self._compaction_channel = kind
            self.say(_printable(event.get("text", "")), end="",
                     style="reasoning" if kind == "reasoning" else None)
            return
        if kind == "compaction_progress" and self._compaction_channel is not None:
            self.say()
            self._compaction_channel = None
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

    def history(self, session_id, count=10):
        found = self.client.conversation(session_id)
        messages = found["messages"][-count:]
        skipped = len(found["messages"]) - len(messages)
        if skipped:
            self.say("  ... %d earlier message(s)" % skipped, style="dim")
        for message in messages:
            if message["role"] == "assistant":
                self.say("model> ", end="")
                last = None
                for kind, words in saved_reply(message["content"]):
                    if self._write(kind, words, last):
                        last = kind
                self.say()
            else:
                who = "you" if message["role"] == "user" else message["role"]
                self.say("%s> %s" % (who, _printable(message["content"])))
        return found

    def _workspace_file(self, session_id):
        if self.state_root is None:
            return None
        return self.state_root / "chat" / "workspaces" / ("%s.json" % session_id.upper())

    @staticmethod
    def _check_private_directory(path):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise OSError("%s is not a directory" % path)
        if info.st_uid != os.getuid():
            raise OSError("%s is not owned by this user" % path)
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise OSError("%s is not private" % path)

    @classmethod
    def _private_directory(cls, path):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path, 0o700)
        cls._check_private_directory(path)

    def _remember_workspace(self, session_id):
        path = self._workspace_file(session_id)
        if path is None:
            return
        if self.workspace_disabled:
            try:
                self._check_private_directory(self.state_root)
                self._check_private_directory(self.state_root / "chat")
                self._check_private_directory(path.parent)
                path.unlink()
            except FileNotFoundError:
                return
            return
        if self.workspace is None:
            return
        self._private_directory(self.state_root)
        self._private_directory(self.state_root / "chat")
        self._private_directory(path.parent)
        descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                descriptor = -1
                json.dump({"version": 1, "workspace": str(self.workspace.root),
                           "read_only": self.workspace.read_only},
                          handle, ensure_ascii=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            os.chmod(path, 0o600)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def _use_workspace(self, path, read_only):
        self.workspace = client_tools.Workspace(path, read_only=read_only)
        os.chdir(self.workspace.root)

    def _clear_workspace(self):
        self.workspace = None
        try:
            os.chdir(self.start_directory)
        except OSError as error:
            self.say("could not return to %s: %s" % (self.start_directory, error), style="warn")

    def _restore_workspace(self, session_id):
        if self.workspace_override:
            if self.workspace is None:
                self._clear_workspace()
                self.workspace_disabled = True
            try:
                self._remember_workspace(session_id)
            except OSError as error:
                self.say("workspace preference was not saved: %s" % error, style="warn")
            return
        path = self._workspace_file(session_id)
        if path is None:
            return
        try:
            self._check_private_directory(self.state_root)
            self._check_private_directory(self.state_root / "chat")
            self._check_private_directory(path.parent)
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                info = os.fstat(descriptor)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) & 0o077
                        or not 1 <= info.st_size <= MAX_WORKSPACE_STATE_BYTES):
                    raise OSError("the state file is not a private regular file")
                with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
                    descriptor = -1
                    record = json.load(handle)
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
        except FileNotFoundError:
            self._clear_workspace()
            return
        except (OSError, ValueError, TypeError) as error:
            self._clear_workspace()
            self.say("saved workspace could not be restored: %s" % error, style="warn")
            return
        try:
            if (not isinstance(record, dict) or record.get("version") != 1
                    or not isinstance(record.get("workspace"), str)
                    or not os.path.isabs(record["workspace"])
                    or type(record.get("read_only")) is not bool):
                raise ValueError("the state file is invalid")
            self._use_workspace(record["workspace"], record["read_only"] or self.read_only_override)
        except (OSError, ValueError, client_tools.ToolError) as error:
            self._clear_workspace()
            self.say("saved workspace %s could not be restored: %s" % (
                record.get("workspace", "?") if isinstance(record, dict) else "?", error), style="warn")
            return
        if self.read_only_override:
            try:
                self._remember_workspace(session_id)
            except OSError as error:
                self.say("workspace preference was not saved: %s" % error, style="warn")
        self.say("restored workspace %s%s" % (
            self.workspace.root, " (read-only)" if self.workspace.read_only else ""), style="dim")

    def resume(self, prefix):
        matches = [item for item in self.client.conversations(500) if item["id"].startswith(prefix.upper())]
        if len(matches) != 1:
            raise GatewayError("%s conversation starts with %s" % ("no" if not matches else "more than one", prefix))
        self.leave()
        found = self.client.conversation(matches[0]["id"])
        self.session = found["id"]
        self._restore_workspace(found["id"])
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
        for _ in range(self.tool_rounds):
            calls = self._round(text, results)
            self.attachments.clear()
            if not calls:
                return
            results = [{"role": "tool", "tool_call_id": call["id"], "content": self._run_call(call)} for call in calls]
        self.say("(stopped after %d rounds of tool calls; say go on to continue)" % self.tool_rounds,
                 style="warn")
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
        last = None
        calls = []
        replay_open = False
        provisional = []
        provisional_last = None
        provisional_saved = False
        provisional_turn = self.tools_on()
        terminal = getattr(self.out, "isatty", lambda: False)()

        def commit():
            nonlocal last, provisional_last, provisional_saved
            if provisional:
                if self._write("text", "".join(provisional), last):
                    last = "text"
                provisional.clear()
            provisional_last = None
            provisional_saved = False

        def retract():
            nonlocal last, provisional_last, provisional_saved
            if provisional_saved and terminal:
                with self.lock:
                    self.out.write("\0338\033[J")
                    self.out.flush()
                last = provisional_last
            provisional.clear()
            provisional_last = None
            provisional_saved = False

        self.suspended = False    # a request starts the model again
        try:
            for kind, value in self.client.send(self.model, self.session, text, self.effort, self.thinking,
                                                self.workspace.tools() if self.tools_on() else None, results):
                if replay_open and kind != "progress":
                    self.say()
                    replay_open = False
                if kind == "session":
                    if value != self.session:
                        self.session = value
                        self.follow(value)
                    try:
                        self._remember_workspace(value)
                    except OSError as error:
                        self.say("workspace preference was not saved: %s" % error, style="warn")
                elif kind == "retract":
                    if value == "text":
                        retract()
                elif kind in ("text", "reasoning"):
                    if kind == "text" and provisional_turn:
                        if terminal:
                            if not provisional_saved:
                                provisional_last = last
                                with self.lock:
                                    self.out.write("\0337")
                                    self.out.flush()
                                provisional_saved = True
                            if self._write(kind, value, last):
                                last = kind
                        else:
                            provisional.append(value)
                    elif self._write(kind, value, last):
                        last = kind
                elif kind == "progress":
                    line = replay_line(value)
                    if line:
                        prefix = "\r" if replay_open else ""
                        replay_open = self.out.isatty()
                        self.say(prefix + "  [%s]" % line, end="" if replay_open else "\n", style="dim")
                elif kind == "calls":
                    commit()
                    calls = value
        except KeyboardInterrupt:
            self.say("\n(interrupted; the gateway finishes the turn)", style="warn")
            return []
        finally:
            if replay_open:
                self.say()
        commit()
        if calls:
            self.say("")
        else:
            self.say("" if last else "(no reply)")
        return calls

    # ---- the model's tools, which run here ----

    def _run_call(self, call):
        name = call["name"]
        arguments = client_tools.parse_arguments(call["arguments"])
        if arguments is None:
            self.say("  [%s: the arguments are not a JSON object]" % name, style="warn")
            return "error: the arguments are not a JSON object"
        if name == "run_command":
            try:
                client_tools.command_timeout(arguments.get("timeout"))
            except client_tools.ToolError as error:
                self.say("  [run_command: %s]" % error, style="warn")
                return "error: %s" % error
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
            if name == "run_command":
                self.say("  [run_command] start: %s"
                         % _printable(" ".join(str(arguments.get("command", "")).split())[:160]), style="tool")
                streamed = []
                self.workspace.on_output = self._stream_run_command(streamed)
                try:
                    result = self.workspace.call(name, arguments)
                    if note:
                        result += "\n[%s]" % note
                    if streamed:
                        self.say("  [run_command] %s" % _printable((result.splitlines() or [""])[0][:160]), style="dim")
                    else:
                        self._show_tool_result(result)    # the result goes between the two markers
                finally:
                    self.workspace.on_output = None
                    self.say("  [run_command] end", style="tool")
            else:
                result = self.workspace.call(name, arguments)
                self._show_tool_result(result)
        except KeyboardInterrupt:
            return "error: interrupted by the user"
        return result

    def _show_tool_result(self, result):
        lines = result.splitlines()
        shown = "\n".join("    " + _printable(line)[:160] for line in lines[:12])
        self.say(shown + ("\n    ... %d more line(s)" % (len(lines) - 12) if len(lines) > 12 else ""), style="dim")

    def _stream_run_command(self, streamed):
        # A run_command chunk, to the terminal as it arrives (remembered so it is not shown twice at the end).
        def forward(chunk):
            streamed.append(chunk)
            with self.lock:
                self.out.write(chunk)
                self.out.flush()
        return forward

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

    def _write(self, kind, words, last):
        if kind == "reasoning" and not self.show_reasoning:
            return False
        if last and last != kind:
            self.say("")
        self.say(_printable(words), end="", style="reasoning" if kind == "reasoning" else None)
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
            elif word == "/compact":
                if self.session == "new":
                    self.say("send a message first: a conversation has to exist before it can be compacted",
                             style="warn")
                else:
                    self.say("compacting conversation...")
                    status = self.client.compact(self.session)
                    self.say("conversation compacted" if status == "compacted"
                             else "nothing to compact: recent messages are already retained")
            elif word == "/fork":
                if self.session == "new":
                    self.say("send a message first: a conversation has to exist before it can be forked",
                             style="warn")
                else:
                    self.say("forking conversation...")
                    result = self.client.fork(self.session)
                    child = result["conversation_id"]
                    self.unfollow()
                    self.session = child
                    try:
                        self._remember_workspace(child)
                    except OSError as error:
                        self.say("workspace preference was not saved: %s" % error, style="warn")
                    self.follow(child)
                    self.say("conversation %s (%s)" % (
                        child, "copy-on-write state" if result.get("mode") == "state"
                        else "replay fallback"), style="dim")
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


def choose_client(args):
    """The client for the gateway the options name: a socket, $MOIRAI_SOCKET, or the default socket."""
    home = getattr(args, "home", None)
    if home is not None:
        home = os.path.expanduser(home)
        if not os.path.isabs(home):
            raise GatewayError("--home must be an absolute path")
    path = args.socket
    if path is None and home is not None:
        path = default_socket(home=home)
    if path is None:
        path = os.environ.get("MOIRAI_SOCKET")
    if path is None:
        path = default_socket(use_suite_home=False)
        if not os.path.exists(path):
            raise GatewayError(
                "no gateway is listening at %s (start one, or give --socket PATH or --home PATH)" % path)
    return NativeClient(os.path.expanduser(path))


def client_state_root(args):
    """The Moirai tree used by this client for private, local preferences."""
    if args.home is not None:
        home = os.path.expanduser(args.home)
        if not os.path.isabs(home):
            raise GatewayError("--home must be an absolute path")
        return Path(home) / ".moirai"
    root = os.environ.get("MOIRAI_PATH")
    if root and not os.path.isabs(root):
        raise GatewayError("MOIRAI_PATH must be an absolute path, not %r" % root)
    return Path(os.path.expanduser(root or "~/.moirai"))


def positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai.chat", description=__doc__.split("\n")[0])
    parser.add_argument("--socket", metavar="PATH", help="the gateway's native socket (default $MOIRAI_SOCKET, else the "
                        "gateway's default socket)")
    parser.add_argument("--home", metavar="ABSOLUTE_PATH",
                        help="use PATH/.moirai/run/moirai.sock; unlike the gateway, moirai-chat does not use "
                             "$MYTH_OF_ER_HOME")
    parser.add_argument("--model", help="the model of a new conversation (default: the gateway's first)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", metavar="ID", help="go on with a conversation (a prefix of its ID will do)")
    group.add_argument("--last", action="store_true", help="go on with the newest conversation")
    parser.add_argument("--list", action="store_true", help="list the newest conversations and exit")
    parser.add_argument("--keep", action="store_true", help="leave the conversation open in the gateway on exit")
    parser.add_argument("--effort", choices=("low", "medium", "xhigh"), help="the reasoning effort (Qwen3.8)")
    parser.add_argument("--no-think", action="store_true", help="disable thinking on models that support it")
    parser.add_argument("--hide-reasoning", action="store_true", help="hide reasoning in replies and history")
    parser.add_argument("--tool-rounds", "--max-tool-rounds", dest="tool_rounds", type=positive_int,
                        default=MAX_ROUNDS, metavar="N",
                        help="maximum client-tool rounds for one message (default: %d)" % MAX_ROUNDS)
    workspace_group = parser.add_mutually_exclusive_group()
    workspace_group.add_argument("--workspace", metavar="DIR",
                                 help="give the model tools (read_file, search, edit_file, run_command) that run here, "
                                      "in DIR, and not on the gateway (Qwen, Granite-H and RWKV-7 models)")
    workspace_group.add_argument("--no-workspace", action="store_true",
                                 help="do not restore a remembered workspace when resuming")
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
    interactive = sys.stdin.isatty()
    try:
        client = choose_client(args)
        state_root = client_state_root(args)
    except GatewayError as error:
        print("moirai.chat: %s" % error, file=sys.stderr)
        return 1
    chat = Chat(client, interactive=interactive, state_root=state_root,
                color=sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    chat.effort, chat.thinking = args.effort, False if args.no_think else None
    chat.show_reasoning, chat.show_events = not args.hide_reasoning, not args.no_events
    chat.tool_rounds = args.tool_rounds
    chat.approval = "yes" if args.yes else "ask"
    chat.suspend_policy = args.suspend
    chat.approvals = args.approvals
    chat.read_only_override = args.read_only
    try:
        if args.workspace:
            chat.workspace_override = True
            chat._use_workspace(args.workspace, args.read_only)
        elif args.no_workspace:
            chat.workspace_override = True
            chat.workspace_disabled = True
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
    except (GatewayError, client_tools.ToolError, OSError, ValueError) as error:
        print("moirai.chat: %s" % error, file=sys.stderr)
        return 1
    chat.run(_lines(interactive), keep=args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
