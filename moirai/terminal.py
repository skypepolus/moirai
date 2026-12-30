"""Local terminal chat using a dedicated Moirae session."""
from __future__ import annotations

import argparse
import json
import shlex
import signal
import sys
from pathlib import Path

from .chat import replay_line
from .coordinator import Coordinator, EngineError, REPLY_IDLE_SECONDS
from .ownership import OwnershipError

MAX_FILE_BYTES = 256 * 1024
HELP = """Commands:
  /file PATH  attach a UTF-8 file to the next message
  /paste      enter a multiline message; finish with a line containing only .
  /model ID   switch the conversation to another configured model
  /title TEXT set the conversation title (empty TEXT clears it)
  /help       show these commands
  /quit       shut down the session and exit
  //TEXT      send a message beginning with /
"""


def _read_file(path):
    with Path(path).expanduser().open("rb") as f:
        content = f.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("file exceeds the 256 KiB attachment limit")
    return content.decode("utf-8")


def _display(text):
    return "".join(ch if (ord(ch) >= 32 and not 127 <= ord(ch) <= 159) or ch in "\n\t"
                   else "\\x%02x" % ord(ch)
                   for ch in text)


def _paste():
    print("Enter text; finish with a line containing only .")
    lines = []
    while True:
        line = input()
        if line == ".":
            return "\n".join(lines)
        lines.append(line)


def _read_prompt(attachments):
    while True:
        text = input("you> ")
        if text == "/quit":
            return None
        if text == "/help":
            print(HELP)
            continue
        if text.startswith("/file "):
            _attach(text, attachments)
            continue
        if text == "/paste":
            text = _paste()
        elif text.startswith(("/model ", "/title ")) or text == "/title":
            command, _, value = text.partition(" ")
            return command[1:], value.strip()
        elif text.startswith("//"):
            text = text[1:]
        elif text.startswith("/"):
            print("Unknown command. Type /help for commands.", file=sys.stderr)
            continue
        if text.strip():
            return "message", text


def _attach(command, attachments):
    try:
        parts = shlex.split(command)
        if len(parts) != 2:
            raise ValueError("use /file PATH (quote paths containing spaces)")
        content = _read_file(parts[1])
        attachments.append((parts[1], content))
        print("Attached %s for the next message." % _display(parts[1]))
    except (OSError, ValueError) as exc:
        print("moirai: cannot attach file: %s" % _display(str(exc)), file=sys.stderr)


def _print_reply(events):
    print("assistant> ", end="", flush=True)
    reason = None
    for event in events:
        if event[0] == "text":
            print(_display(event[1]), end="", flush=True)
        elif event[0] == "control" and event[1] in ("think", "/think"):
            print("<%s>" % event[1], end="", flush=True)
        elif event[0] == "progress":
            print("\r[%s]" % replay_line(event[1]), end="\n" if event[1]["current"] == event[1]["total"]
                  or not sys.stdout.isatty() else "", flush=True)
        elif event[0] == "warning":
            print("\n[Memory warning: %s]" % _display(event[1]), flush=True)
        elif event[0] == "end":
            reason = event[1]
    print()
    if reason == "CAN":
        raise EngineError("the backend failed while generating")


def _switch_model(coordinator, session_id, model):
    if not model:
        print("moirai: specify a model ID", file=sys.stderr)
        return False
    try:
        coordinator.open_managed(model, session_id)
    except (EngineError, OwnershipError, OSError, ValueError) as exc:
        print("moirai: %s" % _display(str(exc)), file=sys.stderr)
        if coordinator.current() is None:
            raise
        return False
    print("Model: %s" % _display(model))
    return True


def chat(coordinator, session_id, model):
    attachments = []
    print("Session: %s  Model: %s" % (session_id, model), flush=True)
    print("Type /help for commands.")
    while True:
        try:
            prompt = _read_prompt(attachments)
        except EOFError:
            print()
            return
        if prompt is None:
            return
        kind, text = prompt
        if kind == "model":
            if _switch_model(coordinator, session_id, text):
                model = text
            continue
        if kind == "title":
            coordinator.set_title(session_id, text)
            print("Title updated.")
            continue
        if attachments:
            context = "\n\n".join("[File: %s]\n%s" % (path, content)
                                   for path, content in attachments)
            text = context + "\n\n" + text
        _print_reply(coordinator.generate(model, [("user", text)], session_id))
        attachments.clear()


def _close_coordinator(coordinator, session_id):
    if coordinator is None:
        return True
    try:
        if session_id is not None and coordinator.current() is not None:
            coordinator.release(session_id)
        return True
    except (OwnershipError, OSError) as exc:
        print("moirai: %s; inspect before resuming" % _display(str(exc)), file=sys.stderr)
        return False
    finally:
        coordinator.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="gateway model configuration")
    parser.add_argument("--model", help="configured model ID")
    parser.add_argument("--resume", metavar="SESSION_ID", help="resume a stopped conversation")
    args = parser.parse_args(argv)
    if args.resume and not args.model:
        parser.error("--resume requires --model")

    coordinator = None
    session_id = None
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise KeyboardInterrupt

    previous = {}
    status = 0
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
        with open(args.config) as f:
            config = json.load(f)
        coordinator = Coordinator(config["models"], config.get("session_root"),
                                  config.get("ready_timeout", 900), config.get("reply_timeout", REPLY_IDLE_SECONDS),
                                  config.get("ownership_root"),
                                  config.get("mcp_servers", {}))
        model = args.model or config.get("default_model") or next(iter(coordinator.models))
        if model not in coordinator.models:
            raise EngineError("unknown model: " + model)
        cfg = coordinator.models[model]
        if not cfg.get("shutdown"):
            raise EngineError("terminal sessions require a configured shutdown command")
        session_id = coordinator.open_managed(model, args.resume or "new")
        chat(coordinator, session_id, model)
    except KeyboardInterrupt:
        print("\nmoirai: stopping", file=sys.stderr)
        status = 130
    except (EngineError, OwnershipError, OSError, ValueError, KeyError, StopIteration) as exc:
        print("moirai: %s" % _display(str(exc)), file=sys.stderr)
        status = 1
    finally:
        stopping = True
        try:
            if not _close_coordinator(coordinator, session_id):
                status = 1
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return status


if __name__ == "__main__":
    sys.exit(main())
