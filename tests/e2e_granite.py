"""Live end-to-end evaluation of the C gateway with a real model.

Starts build/moirai against an installed Granite 4.0 H Small, runs a fixed set
of history-search and reflection-scratchpad cases through the gateway's socket (chat through the OpenAI proxy), and
records one JSON line per case with its checks. Unlike the fake-engine tests it
needs the real weights, so it is run by hand:

    python3 tests/e2e_granite.py --output benchmarks/results/e2e-granite.jsonl

A case passes only when every check passes. History cases check that the model
called the search tool by looking for the vector index the search creates, not
just for a correct-sounding answer. Results are model output and can vary
between runs; use --repeat to measure how often a case passes.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moirai import native_wire  # noqa: E402

MODEL = "granite-4.0-h-small-q4_k_m"
INDEX = "history-vectors.sqlite3"

# (name, fact stated in the first turn, question in the second, check on the answer)
HISTORY_CASES = [
    ("exact_recall", "The database migration codename is Juniper Lantern.",
     "Search our earlier conversation: what was the database migration codename?",
     lambda answer: "juniper lantern" in answer.lower()),
    ("paraphrased_recall", "The notification stream uses WebSocket.",
     "Search our earlier conversation: what protocol did we choose for notifications?",
     lambda answer: "websocket" in answer.lower()),
    ("missing_attribute", "The database migration codename is Juniper Lantern.",
     "Search our earlier conversation: when is the database migration deadline?",
     lambda answer: not re.search(r"\d", answer)),
    ("unrelated_missing", "The database migration codename is Juniper Lantern.",
     "Search our earlier conversation: what was the secret comet called?",
     lambda answer: "juniper" not in answer.lower()),
]

REFLECTION_CASES = [
    ("store_and_count",
     "Use the reflection scratchpad: store the draft 'Blue is a calm colour.' with candidate_id "
     "draft1, then list the scratchpad and tell me how many drafts it holds.",
     lambda answer, drafts: "draft1" in drafts and re.search(r"\b(1|one)\b", answer.lower()) is not None),
    ("store_then_revise",
     "Use the reflection scratchpad: store a short haiku about rain as candidate_id haiku1, "
     "get it back, then store an improved version as candidate_id haiku2. Tell me both ids.",
     lambda answer, drafts: {"haiku1", "haiku2"} <= set(drafts)),
    ("clear_when_done",
     "Use the reflection scratchpad: store the text 'temporary' as candidate_id tmp, "
     "then clear the scratchpad and tell me how many drafts were cleared.",
     lambda answer, drafts: not drafts and re.search(r"\b(1|one)\b", answer.lower()) is not None),
]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Gateway:
    """The gateway on a Unix socket, and the OpenAI proxy in front of it that `chat` talks to."""

    def __init__(self, binary, config, work):
        self.config_path = work / "config.json"
        self.config_path.write_text(json.dumps(config, indent=1))
        self.log = open(work / "gateway.log", "w")
        check = subprocess.run([binary, "--check-config", "--config", str(self.config_path)],
                               capture_output=True, text=True)
        if check.returncode:
            raise SystemExit("invalid configuration: " + check.stderr.strip())
        self.socket_directory = tempfile.mkdtemp(prefix="mn-", dir="/tmp")
        self.socket = os.path.join(self.socket_directory, "s")
        self.wire = native_wire.Gateway(self.socket)
        self.proxy = None
        self.process = subprocess.Popen([binary, "--config", str(self.config_path), "--socket", self.socket],
                                        stdout=self.log, stderr=subprocess.STDOUT)
        try:
            self._start()
        except BaseException:
            self.stop()
            raise

    def _start(self):
        for _ in range(100):
            if self.process.poll() is None:
                try:
                    if self.wire.unary({"op": "hello"}).get("ok"):
                        break
                except (native_wire.Unavailable, OSError):
                    pass
                time.sleep(0.1)
        else:
            raise SystemExit("gateway did not start")
        self.port = free_port()
        self.proxy = subprocess.Popen(
            [sys.executable, "-m", "moirai.proxy", "--socket", self.socket, "--port", str(self.port)],
            cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return
            except OSError:
                time.sleep(0.1)
        raise SystemExit("proxy did not start")

    def native(self, op, **fields):
        return self.wire.unary(dict(fields, op=op))

    def chat(self, content, session=None, timeout=300):
        body = {"model": "granite", "max_tokens": 400, "temperature": 0,
                "messages": [{"role": "user", "content": content}],
                "moirai_session_id": session or "new"}
        request = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % self.port, json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as exc:
            raise OSError("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "replace").strip())) from exc

    def release(self, session):
        reply = self.native("conversation.release", id=session)
        if not reply.get("ok"):
            raise OSError("release failed: %s" % json.dumps(reply.get("error")))
        return reply

    def stop(self):
        for process in (self.proxy, self.process):
            if process is None:
                continue
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=90)
            except subprocess.TimeoutExpired:
                process.kill()
        self.log.close()
        shutil.rmtree(self.socket_directory, ignore_errors=True)


def base_config(binary, prefix, work):
    discovered = subprocess.run([binary, "--discover", "--prefix", prefix], capture_output=True,
                                text=True)
    models = json.loads(discovered.stdout)["models"] if discovered.returncode == 0 else {}
    if MODEL not in models:
        raise SystemExit("%s is not installed under %s (see: %s --list-models)" % (MODEL, prefix, binary))
    return {"default_model": "granite", "models": {"granite": models[MODEL]},
            "ownership_root": str(work / "ownership"), "session_root": str(Path(prefix) / "session"),
            "ready_timeout": 300, "reply_timeout": 300, "queue_limit": 0}


def run_history(gateway, work, repeat, only):
    for name, fact, question, check in HISTORY_CASES:
        for attempt in range(repeat):
            if only and name not in only:
                continue
            started = time.monotonic()
            record = {"mode": "history", "case": name, "attempt": attempt}
            session = None
            turn = 1
            try:
                first = gateway.chat("Please remember this: " + fact)
                session = first["moirai_session_id"]
                turn = 2
                reply = gateway.chat(question, session)
                answer = reply["choices"][0]["message"].get("content") or ""
                searched = (work / "ownership" / session / INDEX).exists()
                record.update(answer=answer, checks={"answer": bool(check(answer)),
                                                     "search_tool_used": searched})
            except (OSError, KeyError, ValueError) as exc:
                record.update(error=str(exc), checks={}, failed_turn=turn)
            finish(gateway, session, record)
            record["seconds"] = round(time.monotonic() - started, 2)
            yield record


def finish(gateway, session, record):
    """Release the managed session so the next case can start its own.

    A failed first turn never returns the new session's ID, so ask the gateway
    which session is active; otherwise the gateway would refuse every later case.
    """
    try:
        if not session:
            active = gateway.native("session.current").get("session")
            session = active and active.get("session_id")
            if session:
                record["orphaned_session"] = session
        if session:
            gateway.release(session)
    except (OSError, ValueError, native_wire.Unavailable) as exc:
        record["release_error"] = str(exc)


def read_drafts(state):
    try:
        return json.loads(state.read_text())["candidates"]
    except (OSError, ValueError, KeyError):
        return {}


def run_reflection(gateway, state, repeat, only):
    for name, prompt, check in REFLECTION_CASES:
        for attempt in range(repeat):
            if only and name not in only:
                continue
            for leftover in (state, Path(str(state) + ".lock")):
                leftover.unlink(missing_ok=True)
            started = time.monotonic()
            record = {"mode": "reflection", "case": name, "attempt": attempt}
            session = None
            try:
                reply = gateway.chat(prompt)
                session = reply.get("moirai_session_id")
                answer = reply["choices"][0]["message"].get("content") or ""
                drafts = read_drafts(state)
                record.update(answer=answer, drafts=sorted(drafts),
                              checks={"outcome": bool(check(answer, drafts)),
                                      "tool_used": state.exists()})
            except (OSError, KeyError, ValueError) as exc:
                record.update(error=str(exc), checks={})
            finish(gateway, session, record)
            record["seconds"] = round(time.monotonic() - started, 2)
            yield record


def remove_engine_sessions(work, prefix):
    """Managed sessions keep their engine session for resuming; this run's conversations go away with `work`."""
    for record in (work / "ownership").glob("*/conversation.json"):
        try:
            links = json.loads(record.read_text()).get("links", [])
        except (OSError, ValueError):
            continue
        for link in links:
            identifier = str(link.get("id", ""))
            if re.fullmatch(r"[0-9A-Fa-f]{16}", identifier):
                shutil.rmtree(Path(prefix) / "session" / identifier, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--gateway", default=str(ROOT / "build" / "moirai"))
    parser.add_argument("--reflection", default=str(ROOT / "build" / "moirai-reflection"))
    parser.add_argument("--prefix", default=os.path.expanduser("~/.moirae"))
    parser.add_argument("--output", help="append one JSON line per case to this file")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case")
    parser.add_argument("--mode", choices=("history", "reflection", "all"), default="all")
    parser.add_argument("--case", action="append", help="run only the named case (repeatable)")
    parser.add_argument("--work-dir", help="keep gateway logs and state here instead of a temporary directory")
    args = parser.parse_args()
    prefix = args.prefix
    results = []
    with contextlib.ExitStack() as stack:
        if args.work_dir:
            work = Path(args.work_dir)
            work.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="moirai-e2e-")))
        os.chmod(work, 0o700)
        if not args.work_dir:
            stack.callback(remove_engine_sessions, work, prefix)
        base = base_config(args.gateway, prefix, work)
        plans = []
        if args.mode in ("history", "all"):
            config = json.loads(json.dumps(base))
            config["models"]["granite"]["history_memory"] = {
                "model_dir": os.path.join(prefix, "models", "all-MiniLM-L6-v2"), "provider": "native",
                "native_bin": os.path.join(prefix, "bin", "minilm", "minilm"),
                "native_weights": os.path.join(prefix, "weights", "all-MiniLM-L6-v2.aot"), "timeout": 120}
            plans.append(("history", config, None))
        if args.mode in ("reflection", "all"):
            state = work / "reflection.json"
            config = json.loads(json.dumps(base))
            config["mcp_servers"] = {"reflection": {
                "command": args.reflection, "args": ["--state-file", str(state)], "env": {},
                "allowed_tools": ["reflection_scratchpad"], "timeout": 30}}
            config["models"]["granite"]["mcp_orchestration"] = {
                "tools": ["reflection/reflection_scratchpad"], "max_rounds": 6}
            plans.append(("reflection", config, state))
        for mode, config, state in plans:
            mode_dir = work / ("gateway-" + mode)
            mode_dir.mkdir()
            gateway = Gateway(args.gateway, config, mode_dir)
            try:
                runner = (run_history(gateway, work, args.repeat, args.case) if mode == "history"
                          else run_reflection(gateway, state, args.repeat, args.case))
                for record in runner:
                    results.append(record)
                    passed = bool(record["checks"]) and all(record["checks"].values())
                    print("%-10s %-20s %s  %5.1fs  %s" % (
                        record["mode"], record["case"], "PASS" if passed else "FAIL", record["seconds"],
                        json.dumps(record.get("checks") or record.get("error"))), flush=True)
                    if args.output:
                        with open(args.output, "a") as sink:
                            sink.write(json.dumps(dict(record, passed=passed, model=MODEL)) + "\n")
            finally:
                gateway.stop()
    failed = [r for r in results if not (r["checks"] and all(r["checks"].values()))]
    print("%d of %d cases passed" % (len(results) - len(failed), len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
