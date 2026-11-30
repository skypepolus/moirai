"""A chat client for a running gateway, over HTTP, with the conversation kept by the gateway.

    python -m moirai.chat --url http://127.0.0.1:8080 [--model ID] [--resume ID | --last] [--list]

It sends each message as the one new user message of a managed conversation (`moirai_session_id`), so the gateway holds
the history, its search, compaction, replay and wake-ups; and it reads the conversation list and a conversation's
messages from the gateway's own endpoints, so it works from another machine. It also shows the tool calls and wake-ups
of its conversation as they happen. It needs only the Python standard library.

The conversation stays open in the gateway while the client runs (a gateway holds one at a time, and a wake-up is
delivered only into the open one); `/quit` releases it unless `--keep` is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MAX_FILE_BYTES = 256 * 1024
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
  /file PATH        attach a UTF-8 file to the next message
  /paste            enter a multiline message; finish with a line containing only .
  /help             this text
  /quit             release the conversation and leave (Ctrl-D too)
  //TEXT            send a message that begins with /
"""


class GatewayError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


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
            message = error.reason
            try:
                message = json.loads(error.read())["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            raise GatewayError(str(message), error.code) from None
        except (urllib.error.URLError, OSError) as error:
            raise GatewayError("cannot reach the gateway at %s: %s" % (self.url, getattr(error, "reason", error))) from None

    def _json(self, method, path, body=None):
        with self._open(method, path, body, timeout=60) as response:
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

    def release(self, session_id):
        self._json("POST", "/v1/moirai/sessions/%s/release" % session_id, {})

    def set_title(self, session_id, title):
        self._json("POST", "/v1/moirai/sessions/%s/title" % session_id, {"title": title})

    def send(self, model, session, text, effort=None, thinking=None):
        """Sends `text` as the new message of conversation `session` ("new" for a new one) and yields what the gateway
        streams back: ("session", ID), ("text", words) and ("finish", reason). Raises GatewayError."""
        body = {"model": model, "moirai_session_id": session, "stream": True,
                "messages": [{"role": "user", "content": text}]}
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
                    return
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
                    if choice.get("finish_reason"):
                        yield ("finish", choice["finish_reason"])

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
        self.attachments = []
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

    def send(self, text):
        if self.attachments:
            context = "\n\n".join("[File: %s]\n%s" % (path, content) for path, content in self.attachments)
            text = context + "\n\n" + text
        attempts = 0
        while True:
            try:
                self._stream(text)
                self.attachments.clear()
                return
            except GatewayError as error:
                # An interrupted turn is still being finished by the gateway: wait for it and send again.
                if error.status in (409, 429, 503) and "release" not in str(error) and attempts < 30:
                    attempts += 1
                    self.say("(waiting for the gateway)", style="dim")
                    time.sleep(2)
                    continue
                raise

    def _stream(self, text):
        reasoning = Reasoning(self.reasoning_on())
        shown = False
        last = "answer"
        try:
            for kind, value in self.client.send(self.model, self.session, text, self.effort, self.thinking):
                if kind == "session":
                    if value != self.session:
                        self.session = value
                        self.follow(value)
                elif kind == "text":
                    for part, words in reasoning.feed(value):
                        shown = self._write(part, words, last) or shown
                        last = part
            for part, words in reasoning.flush():
                shown = self._write(part, words, last) or shown
        except KeyboardInterrupt:
            self.say("\n(interrupted; the gateway finishes the turn)", style="warn")
            return
        self.say("" if shown else "(no reply)")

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


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai.chat", description=__doc__.split("\n")[0])
    parser.add_argument("--url", default=os.environ.get("MOIRAI_URL", "http://127.0.0.1:8080"),
                        help="the gateway (default $MOIRAI_URL, else http://127.0.0.1:8080)")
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
    parser.add_argument("--no-events", action="store_true", help="do not show tool calls and wake-ups")
    args = parser.parse_args(argv)
    token = os.environ.get(args.token_env) if args.token_env else None
    if args.token_env and not token:
        print("moirai.chat: $%s is not set" % args.token_env, file=sys.stderr)
        return 2
    interactive = sys.stdin.isatty()
    chat = Chat(Client(args.url, token), interactive=interactive,
                color=sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    chat.effort, chat.thinking = args.effort, False if args.no_think else None
    chat.show_reasoning, chat.show_events = not args.hide_reasoning, not args.no_events
    try:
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
    except GatewayError as error:
        print("moirai.chat: %s" % error, file=sys.stderr)
        return 1
    chat.run(_lines(interactive), keep=args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
