"""Live check of moving a managed conversation from one model to another through the gateway.

Runs a long conversation on a source model whose compaction summarizes it (so the conversation has a
rolling summary), then asks a target model about facts planted in it, with the target configured as
`compaction` or `transfer`. Between questions it goes back to the source model, so that every question
seeds a fresh engine session in the target (a live session is never compacted or seeded again).

    python3 tests/e2e_switch_transfer.py --gateway-config /tmp/switch.json --source qwen2.5-32b-q4_k_m \\
        --target mamba-codestral-7b-fp16 --paraphrase

The configuration needs both models, `compaction` on the source and `transfer` or `compaction` on the
target; set `retrieval` on the target to carry the matching earlier messages.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2e_recall_transfer as recall  # noqa: E402


def post(port, model, text, session, timeout=1800):
    body = json.dumps({"model": model, "stream": False, "moirai_session_id": session,
                       "messages": [{"role": "user", "content": text}]}).encode()
    request = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, body,
                                     {"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        return data["moirai_session_id"], data["choices"][0]["message"]["content"], time.monotonic() - started, None
    except urllib.error.HTTPError as error:
        detail = json.loads(error.read().decode() or "{}").get("error", {})
        return session, "", time.monotonic() - started, "%s %s" % (error.code, detail.get("message"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--gateway-config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--tokens", type=int, default=3000, help="size of the conversation")
    parser.add_argument("--paraphrase", action="store_true", help="ask in other words")
    parser.add_argument("--facts", default="cat,door,codename,billing,port,deadline", help="which to ask")
    parser.add_argument("--count-tokenizer",
                        default=str(Path("~/.moirae/models/qwen2.5-32b-instruct/tokenizer.json").expanduser()))
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--output")
    args = parser.parse_args()

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.count_tokenizer)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    users = [content for role, content in recall.conversation(args.tokens, count, random.Random(7)) if role == "user"]
    gateway = recall.Gateway(args.gateway_config, args.env)
    rows = []
    try:
        session = "new"
        for number, text in enumerate(users, 1):
            # Short replies: a rebuilt session whose reply is cut off at the engine's cap counts as failed.
            session, _, seconds, error = post(gateway.port, args.source,
                                              text + "\n\n(Reply with the single word Noted.)", session)
            print("source turn %2d/%d  %5.1fs %s" % (number, len(users), seconds, error or ""), flush=True)
            if error:
                raise SystemExit("the source model failed: " + error)
        wanted = args.facts.split(",")
        for key, _, question, words, _ in recall.FACTS:
            if key not in wanted:
                continue
            if args.paraphrase:
                question = recall.PARAPHRASES[key]
            session, reply, seconds, error = post(gateway.port, args.target, question, session)
            row = {"fact": key, "target": args.target, "paraphrase": args.paraphrase, "seconds": round(seconds, 1),
                   "error": error, "reply": reply[:300],
                   "recalled": error is None and all(word in recall.head(reply).lower() for word in words)}
            rows.append(row)
            print("%-9s %-3s %5.1fs %s" % (key, "yes" if row["recalled"] else (error or "no"), seconds,
                                           reply[:70].replace("\n", " ")), flush=True)
            if args.output:
                with open(args.output, "a") as sink:
                    sink.write(json.dumps(row) + "\n")
            # Back to the source, so that the next question seeds a new session in the target.
            session, _, _, error = post(gateway.port, args.source, "Thanks. Reply with one word.", session)
            if error:
                raise SystemExit("could not go back to the source model: " + error)
    finally:
        gateway.close()
    print("\n%d of %d recalled" % (sum(r["recalled"] for r in rows), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
