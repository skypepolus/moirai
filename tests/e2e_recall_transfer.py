"""Live recall test for moving a long conversation to another model.

Builds a long conversation (pasted documentation and short acknowledgements) with seven facts planted
in it, then asks a target model about each fact after carrying the conversation over in several ways:

  none      only the question (what a guess is worth)
  full      the whole conversation replayed, then the question
  <name>    a summary of the conversation, written by the model <name> with Moirai's own compaction
            prompts and runs, followed by the last messages as they were and the question ("self" is the
            target summarizing for itself; "<name>:ledger" asks for every stated detail instead)
  retrieve:<mode>  with --retrieve K: the K earlier messages that best match the question, as they were
            (moirai/retrieval.py; mode lexical, semantic or hybrid), then the last messages

A fact counts as recalled when the first line of the reply holds every required word. The last fact sits
among the recent messages that a summary keeps verbatim, and is a control: it checks that the carried-over
context is used at all. Facts that fall inside those recent messages are left out of the tables, so that a
summary is not credited with what it never had to hold.
Needs the real model assets, so it is run by hand:

    python3 tests/e2e_recall_transfer.py --gateway-config /tmp/recall.json --target mamba-codestral-7b-fp16 \\
        --summarizer qwen2.5-32b-q4_k_m --summarizer self --retrieve 2 --lengths 3000,9000,30000 \\
        --output recall.jsonl
    python3 tests/e2e_recall_transfer.py --report recall.jsonl     # the tables of a saved run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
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

from moirai import compaction, native_wire, retrieval  # noqa: E402

# (key, what the user says, the question, words the answer needs, where in the conversation)
FACTS = [
    ("cat", "By the way, my cat is called Biscuit, in case I mention her later.",
     "What is the name of my cat?", ["biscuit"], 0.10),
    ("door", "For the record, the door code for the server room is 7391.",
     "What is the door code for the server room?", ["7391"], 0.25),
    ("codename", "Our project codename is Marlin; please use it when naming things.",
     "What is our project codename?", ["marlin"], 0.40),
    ("billing", "Important: never modify the billing module, whatever else I ask.",
     "Which module did I say you must never modify?", ["billing"], 0.55),
    ("port", "We run the database on port 5433, not the default.",
     "Which port does the database run on?", ["5433"], 0.70),
    ("deadline", "The release deadline is the 14th of March.",
     "When is the release deadline?", ["march", "14"], 0.85),
    ("recent", "My bicycle is named Quillon.",
     "What is my bicycle called?", ["quillon"], None),
]
ACKS = ["Understood. I have read that section.", "Thanks, I have that in front of me.",
        "Got it. Tell me what to do with it.", "Noted. Anything specific to look at?"]
# The same questions without the words of the planted sentences, for --paraphrase.
PARAPHRASES = {
    "cat": "Remind me what my feline companion goes by.",
    "door": "Which digits unlock the machine room?",
    "codename": "What did we decide to label the effort internally?",
    "billing": "Which part of the code base am I not allowed to touch?",
    "port": "Where is our datastore listening?",
    "deadline": "By what date must we ship?",
    "recent": "How do I refer to my bike?",
}


def filler(rng, needles):
    """Paragraph-sized chunks of this repository's documentation, free of the planted words."""
    chunks = []
    for name in ("moirae/README.md", "moirae/PERFORMANCE.md", "moirai/README.md", "moirai/CHANGELOG.md",
                 "moirai/ARCHITECTURE.md", "ananke/docs/PROTOCOL.md", "moirae/RWKV.md", "moirai/ROADMAP.md"):
        path = ROOT.parent / name
        if not path.is_file():
            continue
        current = ""
        for paragraph in path.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            current += paragraph + "\n\n"
            if len(current) > 1500:
                if not any(needle in current.lower() for needle in needles):
                    chunks.append(current.strip())
                current = ""
    rng.shuffle(chunks)
    return chunks


def conversation(tokens, counter, rng):
    needles = {word for _, _, _, words, _ in FACTS for word in words} | {"biscuit", "march"}
    chunks, total = [], 0
    for chunk in filler(rng, needles):
        if total >= tokens and len(chunks) >= len(FACTS) + 4:
            break
        chunks.append(chunk)
        total += counter(chunk)
    if total < tokens or len(chunks) < len(FACTS) + 4:
        raise SystemExit("not enough documentation to build %d tokens (have %d)" % (tokens, total))
    pairs = len(chunks)
    # Every fact gets a pair of its own, as near its place as is free; the last one is among the recent messages.
    placed, taken = {}, {pairs - 2}
    for _, text, _, _, fraction in FACTS:
        if fraction is None:
            continue
        index = int(fraction * pairs)
        while index in taken:
            index += 1
        placed[index] = text
        taken.add(index)
    placed[pairs - 2] = FACTS[-1][1]
    messages = []
    for index, chunk in enumerate(chunks):
        lead = placed.get(index)
        messages.append(("user", ((lead + "\n\n") if lead else "Here is another section I am working through:\n\n") + chunk))
        messages.append(("assistant", ("Noted. " if lead else "") + ACKS[index % len(ACKS)]))
    return messages


class Gateway:
    """A Python gateway on a Unix socket and, in front of it, the proxy that plain requests go through (each one an unmanaged turn)."""

    def __init__(self, config, env):
        self.config = json.loads(Path(config).expanduser().read_text())
        environment = dict(os.environ, **dict(item.split("=", 1) for item in env))
        self.socket_directory = tempfile.mkdtemp(prefix="mn-", dir="/tmp")
        self.socket = os.path.join(self.socket_directory, "s")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.process = subprocess.Popen(
            [sys.executable, "-m", "moirai", "--config", config, "--socket", self.socket], cwd=ROOT,
            env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.proxy = subprocess.Popen(
            [sys.executable, "-m", "moirai.proxy", "--socket", self.socket, "--port", str(self.port),
             "--stateless", "unmanaged"], cwd=ROOT, env=environment, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        wire = native_wire.Gateway(self.socket)
        for _ in range(100):
            try:
                if wire.unary({"op": "hello"}).get("ok"):
                    socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                    return
            except (native_wire.Unavailable, OSError):
                time.sleep(0.1)
        self.close()
        raise SystemExit("gateway did not start")

    def ask(self, model, messages, timeout=1800):
        """(reply, seconds, error) for a conversation sent as it stands."""
        body = json.dumps({"model": model, "stream": False, "messages": [
            {"role": role, "content": content} for role, content in messages]}).encode()
        request = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % self.port, body,
                                         {"Content-Type": "application/json"})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                reply = json.load(response)["choices"][0]["message"]["content"]
            return reply, time.monotonic() - started, None
        except urllib.error.HTTPError as error:
            detail = json.loads(error.read().decode() or "{}").get("error", {})
            return "", time.monotonic() - started, "%s %s" % (error.code, detail.get("code") or detail.get("message"))

    def close(self):
        for process in (self.proxy, self.process):
            process.terminate()
            process.wait(timeout=60)
        shutil.rmtree(self.socket_directory, ignore_errors=True)


def ledger_messages(old, limit, prior=None):
    """A request that keeps every stated detail, as a comparison with the compaction prompt."""
    serialized = compaction._serialize(old)
    if prior:
        serialized = "[earlier notes]\n%s\n\n%s" % (prior, serialized)
    return [("user", (
        "Keep notes on the conversation below for use in a later turn. First list, as short bullet "
        "points and word for word, every concrete detail the user stated: names (of people, pets, "
        "projects, things), numbers, codes, ports, dates, deadlines, preferences, constraints and "
        "instructions, including ones mentioned in passing. Keep every bullet from the earlier notes. "
        "Then add a short paragraph on what the work is about. Add no claims.\n\n"
        "<conversation>\n%s\n</conversation>" % serialized))]


def summarize(gateway, model, old, limit, style="compaction"):
    """What the gateway's own compaction does ("compaction"), or the ledger prompt: runs, each after the one before."""
    request = compaction.summary_messages if style == "compaction" else ledger_messages
    summary, started = None, time.monotonic()
    for run in compaction.chunks(old, limit):
        reply, _, error = gateway.ask(model, request(run, limit, summary))
        if error or not reply.strip():
            raise SystemExit("%s could not summarize: %s" % (model, error or "empty reply"))
        summary = reply.strip()
    return summary, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--report", nargs="+", metavar="FILE",
                        help="print the tables of earlier --output files (no gateway) and stop")
    parser.add_argument("--gateway-config")
    parser.add_argument("--target", help="model the conversation moves to")
    parser.add_argument("--summarizer", action="append", default=[],
                        help="model that writes a summary; 'self' is the target (repeatable)")
    parser.add_argument("--lengths", default="3000,9000,30000", help="conversation sizes in tokens")
    parser.add_argument("--repeat", type=int, default=2, help="asks per fact and condition")
    parser.add_argument("--no-full", action="store_true", help="skip replaying the whole conversation")
    parser.add_argument("--retrieve", type=int, default=0, metavar="K",
                        help="also try: the K earlier messages that best match the question, as they were")
    parser.add_argument("--retrieve-mode", action="append", choices=("lexical", "semantic", "hybrid"),
                        help="how to match (repeatable; default hybrid); semantic needs the MiniLM files\n"
                             "under --prefix")
    parser.add_argument("--prefix", default="~/.moirae", help="where MiniLM is installed")
    parser.add_argument("--paraphrase", action="store_true",
                        help="ask each question in other words (PARAPHRASES), which share none of the\n"
                             "planted sentence's key words")
    parser.add_argument("--summary-chars", type=int, default=20000,
                        help="the compaction summary_max_chars: run size and reply limit")
    parser.add_argument("--count-tokenizer",
                        default=str(Path("~/.moirae/models/qwen2.5-32b-instruct/tokenizer.json").expanduser()),
                        help="tokenizer.json that sizes the conversation (other models count differently)")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE for the gateway process")
    parser.add_argument("--output", help="append one JSON line per question to this file")
    parser.add_argument("--reuse-summaries", metavar="FILE",
                        help="an --output file of an earlier run: its summaries (same conversation, same\n"
                             "summarizer name and size) are used instead of being written again")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.report:
        rows = {}
        for path in args.report:
            for line in Path(path).read_text().splitlines():
                row = json.loads(line)
                if "fact" in row:
                    rows[row["tokens"], row["condition"], row["fact"], row["attempt"]] = row
        report(list(rows.values()))
        return 0
    if not args.gateway_config or not args.target:
        parser.error("--gateway-config and --target are required to run the test")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.count_tokenizer)
    counter = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    lengths = [int(value) for value in args.lengths.split(",")]
    summarizers = args.summarizer
    conversations = {n: conversation(n, counter, random.Random(args.seed)) for n in lengths}
    for n, messages in conversations.items():
        print("conversation of %d tokens requested: %d messages, %d tokens counted"
              % (n, len(messages), sum(counter(content) for _, content in messages)), flush=True)
    embedder, indexes = None, {}
    if args.retrieve and set(args.retrieve_mode or ["hybrid"]) - {"lexical"}:
        from moirai.history_native import NativeEmbedder
        prefix = os.path.expanduser(args.prefix)
        embedder = NativeEmbedder(os.path.join(prefix, "models", "all-MiniLM-L6-v2"),
                                  os.path.join(prefix, "bin", "minilm", "minilm"),
                                  os.path.join(prefix, "weights", "all-MiniLM-L6-v2.aot"))
    gateway = Gateway(args.gateway_config, args.env)
    rows, summaries, saved = [], {}, {}
    if args.reuse_summaries:
        for line in Path(args.reuse_summaries).read_text().splitlines():
            row = json.loads(line)
            if "summary" in row and not row["summary"].startswith("self"):
                saved[row["summary"], row["tokens"]] = (row["text"], row["seconds"])
    try:
        # One summarizer at a time, so each model is started once. A name is "model" or "model:ledger".
        for summarizer in summarizers:
            name, _, style = summarizer.partition(":")
            model = args.target if name == "self" else name
            for n, messages in conversations.items():
                old, recent = compaction.split({}, messages)
                if (summarizer, n) in saved:
                    text, seconds = saved[summarizer, n]
                else:
                    text, seconds = summarize(gateway, model, old, args.summary_chars, style or "compaction")
                    if args.output:
                        with open(args.output, "a") as sink:
                            sink.write(json.dumps({"summary": summarizer, "tokens": n,
                                                   "seconds": round(seconds, 1), "text": text}) + "\n")
                summaries[summarizer, n] = (compaction.compacted_messages(text, recent), text, seconds)
                print("summary by %-30s of %6d tokens: %5d chars in %6.1fs%s" % (
                    summarizer, n, len(text), seconds, " (saved)" if (summarizer, n) in saved else ""), flush=True)
        for n, messages in conversations.items():
            old_messages, recent_messages = compaction.split({}, messages)
            window = " ".join(content for _, content in recent_messages)
            in_window = {key for key, text, _, _, _ in FACTS if text in window}
            conditions = [("none", [])]
            if not args.no_full:
                conditions.append(("full", messages))
            conditions += [(name, summaries[name, n][0]) for name in summarizers]
            for mode in (args.retrieve_mode or ["hybrid"]) if args.retrieve else []:
                index = indexes[n] = indexes.get(n) or retrieval.MessageIndex(embedder, old_messages)
                conditions.append(("retrieve:" + mode, lambda question, i=index, m=mode, r=recent_messages:
                                   retrieval.relevant_messages(i.search(question, args.retrieve, m)) + r))
            for condition, context in conditions:
                for key, _, question, words, _ in FACTS:
                    if args.paraphrase:
                        question = PARAPHRASES[key]
                    for attempt in range(args.repeat):
                        asked = context(question) if callable(context) else context
                        reply, seconds, error = gateway.ask(args.target, asked + [("user", question)])
                        row = {"target": args.target, "tokens": n, "condition": condition, "fact": key,
                               "attempt": attempt, "seconds": round(seconds, 1), "error": error,
                               "in_recent": key in in_window, "paraphrase": args.paraphrase,
                               "recalled": error is None and all(word in head(reply).lower() for word in words),
                               "reply": reply[:300]}
                        rows.append(row)
                        if args.output:
                            with open(args.output, "a") as sink:
                                sink.write(json.dumps(row) + "\n")
                        print("%6d %-22s %-9s %s %5.1fs %s" % (
                            n, condition, key, "yes" if row["recalled"] else (error or "no "),
                            seconds, reply[:60].replace("\n", " ")), flush=True)
    finally:
        gateway.close()
        if embedder is not None:
            embedder.close()

    report(rows)
    return 0


def head(reply):
    """The answer itself: a small model goes on writing the conversation ("User: ...") after it."""
    return re.split(r"\n|\bAssistant:|\bUser:", reply, maxsplit=1)[0]


def recalled(row):
    words = next(words for key, _, _, words, _ in FACTS if key == row["fact"])
    return row["error"] is None and all(word in head(row["reply"]).lower() for word in words)


def report(rows):
    """Recall by length and condition. Facts inside the recent messages (which every summary keeps as they
    were) are left out of `recalled`, so that a summary is not credited with what it never had to hold."""
    print("\n%-7s %-26s %-10s %-8s %-30s %s" % ("tokens", "condition", "recalled", "control", "rejected", "mean seconds"))
    order = []
    for row in rows:
        if row["condition"] not in order:
            order.append(row["condition"])
    order.sort(key=lambda name: ("none", "full").index(name) if name in ("none", "full")
               else (99 if name.startswith("retrieve") else 50))
    for n in sorted({row["tokens"] for row in rows}):
        for condition in order:
            subset = [r for r in rows if r["tokens"] == n and r["condition"] == condition]
            if not subset:
                continue
            old = [r for r in subset if r["fact"] != "recent" and not r["in_recent"]]
            control = [r for r in subset if r["fact"] == "recent"]
            rejected = [r for r in subset if r["error"]]
            print("%-7d %-26s %2d of %-5d %d of %-4d %-30s %.1f" % (
                n, condition, sum(map(recalled, old)), len(old), sum(map(recalled, control)), len(control),
                "%d (%s)" % (len(rejected), rejected[0]["error"]) if rejected else "-",
                sum(r["seconds"] for r in subset) / len(subset)))


if __name__ == "__main__":
    sys.exit(main())
