"""Stand-in for a Moirae session, speaking PROTOCOL.md without a model.

Roles: session_create, backend, input, output, shutdown. State lives in
$FAKE_MOIRAE_ROOT/<id>/. The reply to "x" is "echo: x" in two segments.
"""
import json
import os
import random
import subprocess
import sys
import time

root = os.environ["FAKE_MOIRAE_ROOT"]
role = sys.argv[1]
sid = sys.argv[sys.argv.index("--session-id") + 1] if "--session-id" in sys.argv else None
d = os.path.join(root, sid) if sid else None
parent_pid = os.getppid()


def parent_of(pid):
    if pid <= 1:
        return 1
    result = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)],
                            capture_output=True, text=True)
    try:
        return int(result.stdout.strip()) if result.returncode == 0 else 1
    except ValueError:
        return 1


owner_pid = parent_of(parent_pid)
next_owner_check = 0


def metadata(end=0, start=0, status=0):
    data = bytearray(296)
    data[0:8] = b"MOIRAE01"
    data[8:12] = (4).to_bytes(4, "little")
    data[12:16] = (296).to_bytes(4, "little")
    data[24:32] = start.to_bytes(8, "little")
    data[32:40] = end.to_bytes(8, "little")
    data[48:52] = int(os.environ.get("FAKE_MOIRAE_CONTEXT_LIMIT", "0")).to_bytes(4, "little")
    data[52:56] = status.to_bytes(4, "little")
    return data


def orphaned():
    global next_owner_check
    if parent_pid == 1 or os.getppid() != parent_pid:
        return True
    now = time.monotonic()
    if owner_pid <= 1 or now < next_owner_check:
        return owner_pid <= 1
    next_owner_check = now + 0.5
    try:
        os.kill(owner_pid, 0)
    except ProcessLookupError:
        return True
    return False


def wait_for(path):
    while not os.path.exists(path) and not orphaned():
        time.sleep(0.02)
    if orphaned():
        raise SystemExit


if role == "session_create":
    counter = root.rstrip("/") + ".creates"
    fail_at = os.environ.get("FAKE_MOIRAE_CREATE_FAIL_AT")
    count = 0
    if os.environ.get("FAKE_MOIRAE_TRACK_CREATES") or fail_at:
        count = int(open(counter).read()) + 1 if os.path.exists(counter) else 1
        open(counter, "w").write(str(count))
    if fail_at:
        # Fails the nth session_create (1-based), once, to test what a gateway does when a start fails.
        if count == int(fail_at):
            print("simulated session_create failure", file=sys.stderr)
            sys.exit(1)
    sid = "%016X" % random.getrandbits(48)  # the clock repeats within a millisecond
    os.makedirs(os.path.join(root, sid), mode=0o700)
    print(sid)
    if os.environ.get("FAKE_MOIRAE_CONTEXT_LIMIT") or os.environ.get("FAKE_MOIRAE_TRACK_USAGE"):
        # The engine writes its build's context limit into the metadata (include/qwen_session.h: offset 48).
        with open(os.path.join(root, sid, "context.meta"), "wb") as f:
            f.write(metadata())
elif role == "backend":
    socket_path = os.path.join(d, "backend.sock")
    try:
        try:
            # A stop file left by the shutdown of an earlier run of this session must not stop this one.
            os.remove(os.path.join(d, "stop"))
        except FileNotFoundError:
            pass
        with open(os.path.join(d, "backend.pid"), "w") as f:
            f.write(str(os.getpid()))
        open(socket_path, "w").close()
        wait_for(os.path.join(d, "stop"))
    finally:
        try:
            os.remove(socket_path)
        except FileNotFoundError:
            pass
elif role == "input":
    data = sys.stdin.buffer.read()
    if os.path.exists(os.path.join(d, "busy")):
        sys.stdout.buffer.write(b"\x15")
    else:
        meta_path = os.path.join(d, "context.meta")
        marked = False
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as f:
                marked = int.from_bytes(f.read(56)[52:56].ljust(4, b"\0"), "little") in (4, 5)
        if marked:
            # The engine marked this session full after a reply (see FAKE_MOIRAE_FULL_AFTER below).
            print("[Input Frontend] Prompt exceeds the context window: the session's context is full "
                  "(status 4).", file=sys.stderr)
            sys.stdout.buffer.write(b"\x18")
            sys.stdout.buffer.flush()
            sys.exit(1)
        frames_path = os.path.join(d, "input_frames")
        used = os.path.getsize(frames_path) if os.path.exists(frames_path) else 0
        full_after = os.environ.get("FAKE_MOIRAE_FULL_AFTER")
        full = full_after and used + len(data) > int(full_after)
        if full:
            # The reply to this prompt fills the session: mark it full the way the engine does, in the
            # layout of include/qwen_session.h (magic, version 4, struct size, status at offset 52).
            meta = metadata(used + len(data), status=4)
            with os.fdopen(os.open(meta_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
                f.write(meta)
        elif os.environ.get("FAKE_MOIRAE_TRACK_USAGE"):
            meta = metadata(used + len(data))
            with os.fdopen(os.open(meta_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
                f.write(meta)
        with open(frames_path, "ab") as f:
            f.write(data)
        segments, taken = [], []
        index = 1
        while index < len(data) - 1:
            kind = data[index]
            end = data.index(b"\x1a", index + 1)
            segment = data[index + 1:end]
            if kind == 0x1f:
                segment = bytes([int(segment[2:], 16)])
            elif kind == 0x1c:
                # A picture: the gateway must have left it where the frontend reads it. Like the frontend, the
                # fake takes the files away once the whole message is read, notes the pictures, and the prompt
                # shows "<picture NAME>".
                incoming = os.path.join(d, "images", "incoming", segment.decode())
                with open(incoming, "rb") as picture:
                    size = len(picture.read())
                taken.append(incoming)
                with open(os.path.join(d, "pictures"), "a") as f:
                    f.write("%s %d\n" % (segment.decode(), size))
                segment = b"<picture " + segment + b">"
            segments.append(segment)
            index = end + 1
        for incoming in taken:
            if os.path.exists(incoming):
                os.remove(incoming)
        text = b"".join(segments).decode("utf-8", "replace")
        limit = os.environ.get("FAKE_MOIRAE_MAX_PROMPT")
        reject = os.environ.get("FAKE_MOIRAE_REJECT")
        if reject or (limit and len(text) > int(limit)):
            # What the real input frontends do when they refuse a prompt.
            print(reject or "[Input Frontend] Prompt exceeds the context window.", file=sys.stderr)
            sys.stdout.buffer.write(b"\x18")
            sys.stdout.buffer.flush()
            sys.exit(1)
        with open(os.path.join(d, "log"), "a") as f:
            f.write(text + "\n")
        if os.environ.get("FAKE_MOIRAE_TRAIL"):
            # Every prompt of every session, in order, for tests that compare two gateways.
            with open(os.environ["FAKE_MOIRAE_TRAIL"], "a") as f:
                f.write(text + "\n--\n")
        with open(os.path.join(d, "input_modes"), "a") as f:
            f.write("raw\n" if "--raw" in sys.argv else "normal\n")
        open(os.path.join(d, "prompt"), "w").write(text)
        sys.stdout.buffer.write(b"\x06")
    sys.stdout.buffer.flush()
elif role == "output":
    replied = 0
    with open(os.path.join(d, "output_args"), "w") as f:
        f.write(" ".join(sys.argv[1:]))  # what the gateway started the frontend with
    try:
        # The backend clears a stale stop file at the same moment; whoever is second finds it gone.
        os.remove(os.path.join(d, "stop"))
    except FileNotFoundError:
        pass
    with open(os.path.join(d, "output.pid"), "w") as f:
        f.write(str(os.getpid()))
    out = sys.stdout.buffer
    time.sleep(float(os.environ.get("FAKE_MOIRAE_START_DELAY", "0")))
    out.write(b"\x01")
    out.flush()
    while not os.path.exists(os.path.join(d, "stop")) and not orphaned():
        p = os.path.join(d, "prompt")
        if os.path.exists(p):
            text = open(p).read()
            os.remove(p)
            progress = os.environ.get("FAKE_MOIRAE_REPLAY_PROGRESS")
            if progress:
                marker = b"\x0f" if progress == "prefill" else b"\x0e"
                for counts in (b"2048/8192", b"8192/8192"):
                    out.write(marker + counts + b"\x1a")
                    out.flush()
            for delay, counts in json.loads(os.environ.get("FAKE_MOIRAE_REPLAY_STEPS", "[]")):
                time.sleep(delay)
                out.write(b"\x0e" + counts.encode("ascii") + b"\x1a")
                out.flush()
            if os.environ.get("FAKE_MOIRAE_STREAM_FOREVER"):
                out.write(b"\x02")
                out.flush()
                while not os.path.exists(os.path.join(d, "stop")) and not orphaned():
                    out.write(b"\x1ea\x1a")
                    out.flush()
                    time.sleep(0.02)
                out.write(b"\x04")
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_HOLD_REPLY"):
                open(os.path.join(d, "waiting"), "w").close()
                wait_for(os.path.join(d, "release"))
            if os.environ.get("FAKE_MOIRAE_COMBINED_TOOLS"):
                # History search, then an MCP tool, then the answer: each reply follows from the last result.
                if '"tool": "local/echo"' in text:
                    out.write(b"\x02\x1ecombined answer\x1a\x03")
                    out.flush()
                    continue
                if "<tool_response>" in text and "excerpt" in text:
                    out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                              b'{"name":"local/echo","arguments":{"text":"hello"}}\x1a\x1d</tool_call>\x1a\x03')
                    out.flush()
                    continue
                if "request both" in text:
                    out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                              b'{"name":"history_semantic_search","arguments":{"query":"old fact"}}'
                              b'\x1a\x1d</tool_call>\x1a\x03')
                    out.flush()
                    continue
            if os.environ.get("FAKE_MOIRAE_HISTORY_TOOL"):
                if "<tool_response>" in text:
                    out.write(b"\x02\x1eremembered answer\x1a\x03")
                    out.flush()
                    continue
                if "request history" in text:
                    junk = os.environ.get("FAKE_MOIRAE_HISTORY_JUNK", "").encode()
                    close = b"" if os.environ.get("FAKE_MOIRAE_HISTORY_NO_CLOSE") else b"\x1d</tool_call>\x1a"
                    out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                              b'{"name":"history_semantic_search","arguments":'
                              b'{"query":"old fact"}}' + junk + b'\x1a' + close + b'\x03')
                    out.flush()
                    continue
            if os.environ.get("FAKE_MOIRAE_EMPTY_CALL"):
                # The model starts a call and stops: some words, an opening marker and nothing else.
                out.write(b"\x02\x1eOk.\x1a\x1d<tool_call>\x1a\x03")
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_REASONING_STAGE"):
                out.write(b"\x02\x1ePlanning live.\x1a")
                out.flush()
                open(os.path.join(d, "reasoning_waiting"), "w").close()
                wait_for(os.path.join(d, "reasoning_release"))
                out.write(b"\x1d</think>\x1a\x1eThe live answer.\x1a\x03")
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_CLIENT_TOOL"):
                # The tool's result: a JSON message for Granite, a sentence for RWKV.
                if '"tool_call_id":' not in text and "The tool returned this output" not in text:
                    repaired = (os.environ.get("FAKE_MOIRAE_CLIENT_TOOL_REPAIR")
                                and "[Moirai tool-format correction]" in text)
                    if os.environ.get("FAKE_MOIRAE_MALFORMED_CLIENT_TOOL") and not repaired:
                        out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                                  b'{"name":"read_file","arguments":"token-secret"}'
                                  b'\x1a\x1d</tool_call>\x1a\x03')
                        out.flush()
                        continue
                    if '"name": "Read"' in text:
                        out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                                  b'{"name":"Read","arguments":{"filepath":"README.md"}}'
                                  b'\x1a\x1d</tool_call>\x1a\x03')
                        out.flush()
                        continue
                    out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                              b'{"name":"read_file","arguments":{"path":"README.md"}}'
                              b'\x1a\x1d</tool_call>\x1a\x03')
                    out.flush()
                    continue
            if os.environ.get("FAKE_MOIRAE_QWEN_CALLS") and (
                    "<tool_response>" not in text or os.environ.get("FAKE_MOIRAE_QWEN_ALWAYS")) and (
                    "Summarize this whole conversation so far" not in text and
                    "<earlier_conversation>" not in text) and (
                    not os.environ.get("FAKE_MOIRAE_QWEN_TRIGGER") or
                    os.environ["FAKE_MOIRAE_QWEN_TRIGGER"] in text):
                # Qwen3.8's reply that calls tools: reasoning, a few words, then each call (the JSON
                # list of FAKE_MOIRAE_QWEN_CALLS holds the text of each) between the call markers.
                configured = os.environ["FAKE_MOIRAE_QWEN_CALLS"]
                repairing = "[Moirai tool-format correction]" in text
                out.write(b"\x02\x1ePlan it.\n\x1a")
                out.flush()
                if repairing and os.environ.get("FAKE_MOIRAE_REPAIR_REASONING_STAGE"):
                    marker = os.path.join(d, "repair_reasoning_waiting")
                    open(marker, "w").close()
                    wait_for(os.path.join(d, "repair_reasoning_release"))
                out.write(b"\x1d</think>\x1a\x1e\n\nChecking.\n\n\x1a")
                if repairing and os.environ.get("FAKE_MOIRAE_QWEN_REPAIR_CALLS"):
                    configured = os.environ["FAKE_MOIRAE_QWEN_REPAIR_CALLS"]
                for call in json.loads(configured):
                    out.write(b"\x1d<tool_call>\x1a\x1e" + call.encode() + b"\x1a\x1d</tool_call>\x1a\x1e\n\x1a")
                out.write(b"\x03")
                out.flush()
                continue
            if (os.environ.get("FAKE_MOIRAE_MUSE_CALLS") and
                    (not os.environ.get("FAKE_MOIRAE_MUSE_TRIGGER") or
                     os.environ["FAKE_MOIRAE_MUSE_TRIGGER"] in text)):
                if "<tool_output name=" in text and not os.environ.get("FAKE_MOIRAE_MUSE_ALWAYS"):
                    out.write(b"\x02\x1eMuse remembered answer\x1a\x03")
                    out.flush()
                    continue
                out.write(b"\x02")
                if not os.environ.get("FAKE_MOIRAE_MUSE_DIRECT"):
                    out.write(b"\x1d<think>\x1a\x1ePlan\x1a\x1ening.\x1a\x1d</think>\x1a")
                out.write(b"\x1eChecking.\x1a")
                configured = os.environ["FAKE_MOIRAE_MUSE_CALLS"]
                if ("[Moirai tool-format correction]" in text and
                        os.environ.get("FAKE_MOIRAE_MUSE_REPAIR_CALLS")):
                    configured = os.environ["FAKE_MOIRAE_MUSE_REPAIR_CALLS"]
                for call in json.loads(configured):
                    out.write(b"\x1d<tool_call>\x1a\x1e" + call.encode() +
                              b"\x1a\x1d</tool_call>\x1a")
                out.write(b"\x03")
                out.flush()
                continue
            triggers = os.environ.get("FAKE_MOIRAE_MCP_TRIGGER", "").split("|")
            if os.environ.get("FAKE_MOIRAE_MCP_TOOL") and any(trigger in text for trigger in triggers):
                # FAKE_MOIRAE_MCP_TRIGGER (texts separated by |) limits the call to prompts that hold one of them.
                tool = os.environ.get("FAKE_MOIRAE_MCP_NAME", "local/echo")
                if (('"tool":"%s"' % tool in text or '"tool": "%s"' % tool in text) and
                        not os.environ.get("FAKE_MOIRAE_MCP_ALWAYS_CALL")):
                    out.write(b"\x02\x1eMCP remembered answer\x1a\x03")
                    out.flush()
                    continue
                arguments = os.environ.get("FAKE_MOIRAE_MCP_ARGS") or (
                    '{"text":"hello"}' if tool == "local/echo" else "{}")
                out.write(b'\x02\x1d<tool_call>\x1a\x1e'
                          b'{"name":"' + tool.encode() + b'","arguments":' + arguments.encode() + b'}'
                          b'\x1a\x1d</tool_call>\x1a\x03')
                out.flush()
                continue
            live_request = "Summarize this whole conversation so far" in text
            if live_request and os.environ.get("FAKE_MOIRAE_SUMMARY_CALL"):
                # A model that answers the request to summarize itself with a tool call, as one may when it has tools.
                out.write(b'\x02\x1d<tool_call>\x1a\x1e{"name":"read_file","arguments":{}}\x1a\x1d</tool_call>\x1a\x03')
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_SUMMARY") is not None and ("<earlier_conversation>" in text or live_request):
                # A summarization request gets a short fixed answer instead of an echo of the whole prompt.
                # FAKE_MOIRAE_SUMMARY_FAIL=1 ends it with CAN every time, "once" only the first time.
                # FAKE_MOIRAE_SUMMARY_CUT=1 ends it with ETB, as the engine's generation cap does.
                mode = os.environ.get("FAKE_MOIRAE_SUMMARY_FAIL")
                marker = os.path.join(root, "summary_failed")
                failing = mode == "1" or (mode == "once" and not os.path.exists(marker))
                if failing:
                    open(marker, "w").close()
                reasoning = os.environ.get("FAKE_MOIRAE_SUMMARY_REASONING")
                out.write(b"\x02")
                if reasoning is not None:
                    out.write(b"\x1d<think>\x1a\x1e" + reasoning.encode() +
                              b"\x1a\x1d</think>\x1a")
                    out.flush()
                    if os.environ.get("FAKE_MOIRAE_SUMMARY_REASONING_STAGE"):
                        waiting = os.path.join(d, "summary_reasoning_waiting")
                        open(waiting, "w").close()
                        wait_for(os.path.join(d, "summary_reasoning_release"))
                out.write(b"\x1e" + os.environ["FAKE_MOIRAE_SUMMARY"].encode() + b"\x1a" +
                          (b"\x18" if failing else b"\x17" if os.environ.get("FAKE_MOIRAE_SUMMARY_CUT") else b"\x03"))
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_TEXT_STAGE"):
                out.write(
                    b"\x02\x1d</think>\x1a\x1eSTREAMED_NORMAL_FIRST\x1a")
                out.flush()
                waiting = os.path.join(d, "text_waiting")
                open(waiting, "w").close()
                wait_for(os.path.join(d, "text_release"))
                out.write(b"\x1e STREAMED_NORMAL_LAST\x1a\x03")
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_SHORT_REPLY"):
                out.write(b"\x02\x1eok\x1a\x03")
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_BROKEN_CHARACTER"):
                # "a", the first two bytes of a three-byte character, a control token, then "x".
                out.write(b"\x02\x1ea\x1a\x1f\\xE2\x1a\x1f\\x82\x1a\x1d<think>\x1a\x1ex\x1a\x03")
                out.flush()
                continue
            if os.environ.get("FAKE_MOIRAE_CONTROL"):
                out.write(b"\x02\x1dthink\x1a\x1eecho: \x1a")
            else:
                out.write(b"\x02\x1eecho: \x1a")
            out.flush()
            time.sleep(0.05)
            replied += 1
            # FAKE_MOIRAE_FAIL_NTH=N fails the Nth reply of an engine process (the later ones go well).
            end = (b"\x18" if os.environ.get("FAKE_MOIRAE_REPLY_FAIL")
                   or str(replied) == os.environ.get("FAKE_MOIRAE_FAIL_NTH")
                   else b"\x17" if os.environ.get("FAKE_MOIRAE_REPLY_ETB") else b"\x03")
            out.write(b"\x1e" + text.encode() + b"\x1a" + end)
            out.flush()
        time.sleep(0.02)
    out.write(b"\x04")
elif role == "shutdown":
    if "--rollback-to" in sys.argv:
        if not os.environ.get("FAKE_MOIRAE_ROLLBACK"):
            print("rollback is not supported by this fake backend", file=sys.stderr)
            sys.exit(2)
        target = int(sys.argv[sys.argv.index("--rollback-to") + 1])
        meta_path = os.path.join(d, "context.meta")
        with open(meta_path, "wb") as f:
            f.write(metadata(end=target))
        with open(os.path.join(d, "rollback"), "a") as f:
            f.write(str(target) + "\n")
        print("rolled back to", target)
        sys.exit(0)
    open(os.path.join(d, "stop"), "w").close()
    time.sleep(float(os.environ.get("FAKE_MOIRAE_SHUTDOWN_DELAY", "0.2")))
    if os.environ.get("FAKE_MOIRAE_SHUTDOWN_FAIL"):
        print("simulated shutdown failure", file=sys.stderr)
        sys.exit(1)
