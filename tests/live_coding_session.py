"""A long coding session against a running gateway with a real model (by hand; it is not part of `make test`).

    python3 tests/live_coding_session.py --url http://127.0.0.1:8081 --model qwen3.8-27b-q4_k_m \\
        [--modules 30] [--slow-every 8 --slow-seconds 12] [--thinking] [--out session.jsonl]

It makes a project of small modules, each with a bug that its test catches, and has the model fix them one after the
other through the client's own tools (moirai/client_tools.py), in one managed conversation. The conversation grows with
every module, so it shows what happens near the context limit and across a compaction; every `--slow-every` rounds the
client sits on the tool results for `--slow-seconds` (as a slow command would), which lets a gateway configured with
`client_tool_idle_seconds` stop the engine, and the next request shows what starting it again costs. One JSON line per
round goes to `--out`; a summary and the project's test result are printed at the end. The gateway has to be started with
a managed-conversation configuration (the dashboard's does).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moirai import client_tools  # noqa: E402
from moirai.chat import Client, GatewayError  # noqa: E402

# (name, correct body, buggy body, checks): each module has a function whose bug its test catches.
TEMPLATES = [
    ("average", "return sum(values) / len(values)", "return sum(values) / (len(values) + 1)",
     "self.assertEqual(M.average([2, 4, 6]), 4)"),
    ("largest", "return max(values)", "return sorted(values)[-2]", "self.assertEqual(M.largest([3, 9, 4]), 9)"),
    ("count_vowels", "return sum(1 for c in text.lower() if c in 'aeiou')",
     "return sum(1 for c in text if c in 'aeiou')", "self.assertEqual(M.count_vowels('ApplE'), 2)"),
    ("clamp", "return max(low, min(high, value))", "return min(low, max(high, value))",
     "self.assertEqual(M.clamp(15, 0, 10), 10)"),
    ("first_word", "return text.split()[0] if text.split() else ''", "return text.split(' ')[1] if text else ''",
     "self.assertEqual(M.first_word('hello world'), 'hello')"),
    ("is_even", "return n % 2 == 0", "return n % 2 == 1", "self.assertTrue(M.is_even(4))"),
    ("total_price", "return round(sum(p * q for p, q in items), 2)", "return round(sum(p + q for p, q in items), 2)",
     "self.assertEqual(M.total_price([(1.5, 2), (2.0, 3)]), 9.0)"),
    ("reverse_words", "return ' '.join(reversed(text.split()))", "return ' '.join(text.split()[::-1][1:])",
     "self.assertEqual(M.reverse_words('a b c'), 'c b a')"),
]
PARAMS = {"average": "values", "largest": "values", "count_vowels": "text", "clamp": "value, low, high",
          "first_word": "text", "is_even": "n", "total_price": "items", "reverse_words": "text"}
DOC = ('    """{summary}\n\n    The function is small on purpose; it exists so that a session has many things to read.\n'
       '    Module {number} of the project, written for the gateway\'s live coding session. Nothing here is special:\n'
       '    the behaviour is the one the name says, and the test beside it states it in one line.\n    """\n')


def filler(number):
    """Correct code that has to be read past: a table of settings and two helpers (about 3,000 characters)."""
    rows = "".join("    \"setting_%02d_%02d\": {\"limit\": %d, \"label\": \"entry %d of module %d\", \"enabled\": %s},\n"
                   % (number, row, 10 * row + number, row, number, "True" if row % 3 else "False") for row in range(1, 19))
    return ("SETTINGS = {\n%s}\n\n\ndef enabled_settings():\n    \"\"\"The names of the settings that are switched on.\"\"\"\n"
            "    return sorted(name for name, entry in SETTINGS.items() if entry[\"enabled\"])\n\n\n"
            "def total_limit():\n    \"\"\"The sum of the limits of the settings that are switched on.\"\"\"\n"
            "    return sum(entry[\"limit\"] for entry in SETTINGS.values() if entry[\"enabled\"])\n\n\n" % rows)


def make_project(root, count):
    names = []
    for number in range(1, count + 1):
        name, good, bad, check = TEMPLATES[(number - 1) % len(TEMPLATES)]
        module = "mod_%02d" % number
        names.append(module)
        helper = "def describe_%s():\n    return 'module %d: %s'\n\n\n" % (name, number, name)
        (root / (module + ".py")).write_text(
            "\"\"\"Module %d.\"\"\"\n\n\n%s%sdef %s(%s):\n%s    %s\n" % (
                number, filler(number), helper, name, PARAMS[name], DOC.format(summary="The " + name.replace("_", " ") + " of the input.",
                                                              number=number), bad))
        (root / ("test_%s.py" % module)).write_text(
            "import unittest\n\nimport %s as M\n\n\nclass T(unittest.TestCase):\n    def test_it(self):\n        %s\n\n\n"
            "if __name__ == '__main__':\n    unittest.main()\n" % (module, check))
    return names


def now():
    return time.monotonic()


def readiness(url):
    try:
        with urllib.request.urlopen(url + "/ready", timeout=10) as response:
            return json.loads(response.read()).get("status")
    except urllib.error.HTTPError as error:
        return json.loads(error.read()).get("status")
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--modules", type=int, default=36)
    parser.add_argument("--slow-every", type=int, default=0, help="every N-th round of tool calls, wait --slow-seconds")
    parser.add_argument("--slow-seconds", type=float, default=12.0)
    parser.add_argument("--thinking", action="store_true", help="let the model reason (default: not)")
    parser.add_argument("--max-rounds", type=int, default=400)
    parser.add_argument("--out", default="live_session.jsonl")
    parser.add_argument("--keep", action="store_true", help="keep the project directory and the conversation")
    args = parser.parse_args()

    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"    # the model's test runs must see its edits at once
    client = Client(args.url)
    workspace_dir = Path(tempfile.mkdtemp(prefix="moirai-live-"))
    modules = make_project(workspace_dir, args.modules)
    workspace = client_tools.Workspace(workspace_dir)
    task = ("This project has %d modules, %s to %s. Each has a bug that its test (test_mod_NN.py) catches. Fix them one "
            "at a time, in order: read the module, run its test with `python3 -m unittest test_mod_NN` in the project "
            "directory, fix the bug with edit_file, run the test again, then go on to the next module. After the last "
            "one run `python3 -m unittest discover` and report how many tests passed. Be brief." % (
                args.modules, modules[0], modules[-1]))
    print("project:", workspace_dir, file=sys.stderr)
    session, results, text, rounds, log = "new", None, task, 0, open(args.out, "w")
    sent_chars, last_tokens_estimate, failure = 0, 0, None
    started_all = now()
    while rounds < args.max_rounds:
        rounds += 1
        before = readiness(args.url) if results is not None else None
        began = now()
        first = None
        calls, reply, finish = [], [], None
        sent_chars += len(text or "") + sum(len(r["content"]) for r in results or ())
        try:
            for kind, value in client.send(args.model, session, text, None, bool(args.thinking) or False,
                                           workspace.tools(), results):
                if kind == "session":
                    session = value
                elif first is None and kind in ("reasoning", "text", "calls", "finish"):
                    first = now() - began
                if kind == "text":
                    reply.append(value)
                elif kind == "calls":
                    calls = value
                elif kind == "finish":
                    finish = value
        except GatewayError as error:
            failure = "%s (HTTP %s)" % (error, error.status)
            log.write(json.dumps({"round": rounds, "error": failure, "approx_tokens": int(sent_chars / 3.5)}) + "\n")
            break
        total = now() - began
        sent_chars += sum(len(c["arguments"]) + len(c["name"]) for c in calls) + len("".join(reply))
        row = {"round": rounds, "approx_tokens": int(sent_chars / 3.5), "first_s": round(first or total, 2),
               "total_s": round(total, 2), "state_before": before, "calls": [c["name"] for c in calls],
               "finish": finish}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print("%3d ~%5d tok  first %6.2fs  total %6.2fs  before=%-9s %s" % (
            rounds, row["approx_tokens"], row["first_s"], row["total_s"], before, ",".join(row["calls"]) or finish),
            file=sys.stderr)
        if not calls:
            break
        results = []
        for call in calls:
            arguments = client_tools.parse_arguments(call["arguments"])
            output = "error: the arguments are not a JSON object" if arguments is None else \
                workspace.call(call["name"], arguments)
            results.append({"role": "tool", "tool_call_id": call["id"], "content": output})
        text = None
        if args.slow_every and rounds % args.slow_every == 0:
            time.sleep(args.slow_seconds)    # a slow command: the gateway may stop the engine meanwhile
    done = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(workspace_dir)],
                          capture_output=True, text=True, cwd=workspace_dir)
    summary = {"rounds": rounds, "seconds": round(now() - started_all), "failure": failure,
               "tests": done.stderr.strip().splitlines()[-1] if done.stderr.strip() else done.stdout.strip(),
               "conversation": session, "project": str(workspace_dir)}
    print(json.dumps(summary, indent=1))
    if not args.keep and session != "new":
        try:
            client.release(session)
        except GatewayError:
            pass


if __name__ == "__main__":
    main()
