"""The C gateway offers the same earlier messages as the Python gateway, on a real MiniLM.

Builds tests/retrieval_probe.c (src/retrieval.c and src/history.c without the rest of the gateway), then
asks both implementations, for conversations of a few thousand tokens with seven planted facts, which
earlier messages bear on each question (as asked, and in other words), in every mode. The blocks they
write must be identical. Needs the real MiniLM assets, so it is run by hand:

    python3 tests/e2e_retrieval_parity.py [--tokens 5000,20000]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from e2e_recall_transfer import FACTS, PARAPHRASES, conversation  # noqa: E402
from moirai import compaction, history_vectors, retrieval  # noqa: E402

MINILM = {"model_dir": "~/.moirae/models/all-MiniLM-L6-v2", "native_bin": "~/.moirae/bin/minilm/minilm",
          "native_weights": "~/.moirae/weights/all-MiniLM-L6-v2.aot"}
SOURCES = ["tests/retrieval_probe.c", "src/retrieval.c", "src/history.c", "src/wordpiece.c", "src/json.c",
           "src/buf.c", "src/proc.c", "third_party/sqlite/sqlite3.c"]


def build(target):
    subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-O2", "-std=c99", "-Wall", "-Wextra",
                    "-D_POSIX_C_SOURCE=200809L", "-D_DARWIN_C_SOURCE", "-D_DEFAULT_SOURCE", "-I../ananke/include",
                    "-Ithird_party/sqlite", *SOURCES, "-o", str(target), "-lpthread"], cwd=ROOT, check=True)


def in_c(probe, options, messages, question):
    request = json.dumps({"retrieval": options, "question": question,
                          "messages": [{"role": role, "content": content} for role, content in messages]})
    run = subprocess.run([str(probe)], input=request, capture_output=True, text=True, timeout=600)
    if run.returncode:
        raise SystemExit("probe failed: " + run.stderr)
    return run.stdout


def in_python(options, messages, question):
    mode = options["mode"]
    messages = [(role, content) for role, content in messages if role != "system"]
    if mode == "lexical":
        found = retrieval.MessageIndex(None, messages).search(question, options["limit"], mode)
    else:
        with history_vectors._embedding(os.path.expanduser(options["model_dir"]), "native",
                                        os.path.expanduser(options["native_bin"]),
                                        os.path.expanduser(options["native_weights"])) as embedder:
            found = retrieval.MessageIndex(embedder, messages).search(
                question, options["limit"], mode, options["min_score"])
    return compaction.excerpt_text(found, "the latest question") if found else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="5000", help="comma-separated conversation sizes")
    arguments = parser.parse_args()
    probe = Path("/tmp/moirai-retrieval-probe")
    build(probe)
    differences = checked = 0
    for size in (int(item) for item in arguments.tokens.split(",")):
        messages = conversation(size, lambda text: len(text) // 4, random.Random(size))
        questions = [question for _, _, question, _, _ in FACTS] + list(PARAPHRASES.values())
        questions.append("What was the weather like on the moon last Tuesday?")  # nothing matches
        questions.append(FACTS[1][2] + " " + "Please answer in full detail. " * 30)  # cut at 400 characters
        for mode in ("lexical", "semantic", "hybrid"):
            options = {"mode": mode, "limit": 2} if mode == "lexical" else dict(
                MINILM, mode=mode, limit=2, min_score=0.25)
            for question in questions:
                expected = in_python(options, messages, question)
                actual = in_c(probe, options, messages, question)
                checked += 1
                if expected != actual:
                    differences += 1
                    print("DIFFERENT (%d tokens, %s): %r\n  python: %r\n  c:      %r"
                          % (size, mode, question[:60], expected[:300], actual[:300]))
    print("%d questions checked, %d different" % (checked, differences))
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
