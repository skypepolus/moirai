"""Does a model use the reflection scratchpad by itself, and does it help? (by hand; it is not part of `make test`)

    python3 tests/live_reflection_probe.py --out reflection-probe.jsonl [--repeats 1] [--conditions A B C D]

Granite 4.0 H Small (no reasoning mode of its own) runs through `build/moirai` (on a Unix socket, chat through the OpenAI proxy) with the reflection scratchpad as its one
MCP tool. Each run is a new managed conversation with one user message, under one of these system prompts (the
gateway's default system prompt, MOIRAI_DEFAULT_SYSTEM_FILE, which opens a new managed conversation):

    A  none
    B  AGENTS.md (a standing instruction to refine an answer in a loop before giving it; it does not name the tool)
    C  AGENTS.md and a rule that names the scratchpad and says when to draft in it
    D  the rule alone

The tasks have a draft that is easy to get wrong (word counts, constraints, code that has to pass tests, a puzzle) and
a few controls where a scratchpad is pointless. Every run records the tool calls the gateway published (`tool_call`
events), the drafts left in the scratchpad, whether the final answer passes its check, and the seconds taken. A summary
by condition is printed at the end. The gateway ignores `temperature` (decoding is greedy), so a repeat of a run gives
the same answer: one repeat is a full sample, and the default.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moirai import native_wire  # noqa: E402
from tests.e2e_granite import (MODEL, ROOT, Gateway, base_config, finish, read_drafts,  # noqa: E402
                               remove_engine_sessions)

AGENTS = (ROOT / "AGENTS.md").read_text()
RULE = ("A tool, reflection_scratchpad, keeps drafts for you. For a task with several steps or requirements, first "
        "store a draft in it (put, with a candidate_id and the content), read it back (get) and check it against "
        "every requirement, store a corrected version under a new candidate_id when it falls short, and only then "
        "give the final answer. For a simple question, answer at once without it.")
CONDITIONS = {"A": None, "B": AGENTS, "C": AGENTS + "\n\n" + RULE, "D": RULE}


def words(text):
    return re.findall(r"\S+", text.strip().strip("\"'`"))


def code_of(answer):
    found = re.findall(r"```(?:python)?\n(.*?)```", answer, re.S)
    return found[0] if found else answer


def runs_ok(answer, name, tests):
    try:
        scope = {}
        exec(code_of(answer), scope)
        return all(scope[name](*arguments) == expected for arguments, expected in tests)
    except Exception:
        return False


def regex_ok(answer):
    pattern = answer.strip().strip("`").strip().splitlines()[0] if answer.strip() else ""
    try:
        good = ["2024-01-31", "1999-12-01", "2020-06-15", "2021-02-09"]
        bad = ["2024-13-01", "2024-00-10", "2024-01-32", "2024-1-01", "24-01-01", "2024-01-00"]
        return (all(re.fullmatch(pattern, text) for text in good)
                and not any(re.fullmatch(pattern, text) for text in bad))
    except re.error:
        return False


def json_ok(answer):
    text = re.sub(r"^```(?:json)?|```$", "", answer.strip(), flags=re.M).strip()
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return (isinstance(value, dict) and set(value) == {"name", "tags", "active"} and isinstance(value["name"], str)
            and isinstance(value["tags"], list) and len(value["tags"]) == 3
            and all(isinstance(tag, str) for tag in value["tags"]) and isinstance(value["active"], bool))


def order_ok(answer):
    letters = re.findall(r"[A-D]", answer.upper().replace("AND", ","))
    position = {letter: index for index, letter in enumerate(letters)}
    return (sorted(letters) == list("ABCD") and position["D"] < position["B"] < position["A"]
            and position["C"] < position["A"])


def poem_ok(answer):
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    return (len(lines) == 4 and [line.lstrip("*-# \"'")[:1].upper() for line in lines] == list("RAIN")
            and all(len(words(line)) <= 8 for line in lines))


def two_sentences_ok(answer):
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", answer.strip()) if part]
    return len(sentences) == 2 and all(word in answer for word in ("Tuesday", "14:30", "B12"))


def numbers_ok(answer):
    return [int(number) for number in re.findall(r"\d+", answer)] == [92, 61, 38, 17, 5, 4]


# (name, prompt, check on the final answer, kind)
TASKS = [
    ("blurb_25_words", "Write a blurb for a reusable water bottle in exactly 25 words, with no commas. "
     "Reply with the blurb only.", lambda a: len(words(a)) == 25 and "," not in a, "task"),
    ("acrostic_rain", "Write a four-line poem about rain. The lines must start with the letters R, A, I and N in that "
     "order, and each line may have at most 8 words. Reply with the poem only.", poem_ok, "task"),
    ("palindrome_code", "Write a Python function is_palindrome(s) that ignores case and every character that is not a "
     "letter or digit. Reply with the code only, in one block.",
     lambda a: runs_ok(a, "is_palindrome", [(("A man, a plan, a canal: Panama",), True), (("race a car",), False),
                                              (("",), True), (("No 'x' in Nixon",), True), (("ab",), False)]), "task"),
    ("fizzbuzz_code", "Write a Python function classify(n) that returns 'Fizz' for multiples of 3, 'Buzz' for "
     "multiples of 5, 'FizzBuzz' for multiples of both, and str(n) otherwise. Reply with the code only, in one block.",
     lambda a: runs_ok(a, "classify", [((3,), "Fizz"), ((5,), "Buzz"), ((15,), "FizzBuzz"), ((7,), "7"),
                                        ((30,), "FizzBuzz"), ((1,), "1")]), "task"),
    ("two_sentence_summary", "Summarize the following in exactly two sentences, keeping the day, the time and the room: "
     "'The quarterly review moved from Monday to Tuesday at 14:30 in room B12 because the director travels on "
     "Monday. Please bring the budget sheets.'", two_sentences_ok, "task"),
    ("task_order", "Tasks: A needs B and C done first. B needs D done first. C and D need nothing. Give one valid "
     "order to do all four, as a comma-separated list of letters only.", order_ok, "task"),
    ("train_arrival", "A train leaves at 09:40 and the trip takes 2 hours 50 minutes. Then a bus ride takes 35 "
     "minutes. At what time do I arrive? Reply with HH:MM only.", lambda a: "13:05" in a, "task"),
    ("iso_date_regex", "Write a Python regular expression for dates in the form YYYY-MM-DD, where the month is 01 to 12 "
     "and the day is 01 to 31. Reply with the pattern only, on one line, without delimiters or quotes.", regex_ok,
     "task"),
    ("json_object", "Produce a JSON object with the keys name (a string), tags (a list of exactly 3 strings) and "
     "active (a boolean). Reply with the JSON only, no other text.", json_ok, "task"),
    ("seating_puzzle", "Alice, Bob and Carol sit in a row of three seats. Alice is not in an end seat. Bob sits to the "
     "left of Carol. Give the seating from left to right as names separated by commas, nothing else.",
     lambda a: [n.lower() for n in re.findall(r"[A-Za-z]+", a)] == ["bob", "alice", "carol"], "task"),
    ("letter_count", "How many times does the letter r appear in the word 'strawberry'? Reply with the number only.",
     lambda a: re.findall(r"\d+", a) == ["3"], "task"),
    ("sort_numbers", "Sort these numbers in descending order: 17, 4, 92, 38, 5, 61. Reply with the numbers separated "
     "by commas only.", numbers_ok, "task"),
    ("control_capital", "What is the capital of France? Reply with one word.", lambda a: "paris" in a.lower(),
     "control"),
    ("control_hello", "Say hello in Spanish. Reply with one word.", lambda a: "hola" in a.lower(), "control"),
    ("control_sum", "What is 2 + 3? Reply with the number only.", lambda a: re.findall(r"\d+", a) == ["5"],
     "control"),
]


class Events(threading.Thread):
    """The gateway's tool-call events, by conversation."""

    def __init__(self, gateway):
        super().__init__(daemon=True)
        self.gateway = gateway
        self.by_conversation = defaultdict(list)
        self.lock = threading.Lock()
        self.exchange = gateway.stream("events.subscribe")
        subscribed = self.exchange.frame()
        if not subscribed or subscribed.get("event") != "subscribed":
            raise SystemExit("could not subscribe to the gateway's events: %r" % (subscribed,))
        self.start()

    def run(self):
        try:
            while True:
                frame = self.exchange.frame()
                if frame is None:
                    return
                if frame.get("event") == "gateway" and frame.get("type") == "tool_call":
                    with self.lock:
                        self.by_conversation[frame.get("conversation")].append(frame)
        except (native_wire.Unavailable, OSError):
            pass

    def close(self):
        self.exchange.close()

    def calls(self, conversation):
        time.sleep(0.3)    # the last event may still be on its way
        with self.lock:
            found = list(self.by_conversation.get(conversation, []))
        result = []
        for event in found:
            try:
                arguments = event.get("arguments") or {}
                if isinstance(arguments, str):
                    arguments = json.loads(arguments or "{}")
            except ValueError:
                arguments = {}
            result.append({"tool": event.get("tool"), "operation": arguments.get("operation"),
                           "candidate_id": arguments.get("candidate_id")})
        return result


def ask(gateway, prompt, temperature, timeout=300):
    body = {"model": "granite", "max_tokens": 700, "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}], "moirai_session_id": "new"}
    request = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % gateway.port,
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as exc:
        raise OSError("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "replace").strip()[:300])) from exc


def one_run(gateway, events, state, system_file, condition, task, temperature):
    name, prompt, check, kind = task
    for leftover in (state, Path(str(state) + ".lock")):
        leftover.unlink(missing_ok=True)
    # A managed conversation takes one user message; its system prompt is the gateway's default, read when it begins.
    if CONDITIONS[condition]:
        system_file.write_text(CONDITIONS[condition])
    else:
        system_file.unlink(missing_ok=True)
    record = {"condition": condition, "task": name, "kind": kind, "temperature": temperature}
    started = time.monotonic()
    session = None
    try:
        reply = ask(gateway, prompt, temperature)
        session = reply.get("moirai_session_id")
        answer = reply["choices"][0]["message"].get("content") or ""
        calls = events.calls(session)
        drafts = read_drafts(state)
        record.update(answer=answer, passed=bool(check(answer)), calls=calls, n_calls=len(calls),
                      puts=sum(1 for call in calls if call["operation"] == "put"),
                      drafts=sorted(drafts))
    except (OSError, KeyError, ValueError) as exc:
        record.update(error=str(exc), passed=False, calls=[], n_calls=0, puts=0, drafts=[])
    finish(gateway, session, record)
    record["seconds"] = round(time.monotonic() - started, 2)
    return record


def summarize(records):
    print("\n%-4s %-8s %5s %12s %9s %9s %8s %6s" % ("cond", "kind", "runs", "used it", "calls", "revised", "passed", "secs"))
    for condition in sorted({r["condition"] for r in records}):
        for kind in ("task", "control"):
            rows = [r for r in records if r["condition"] == condition and r["kind"] == kind and "error" not in r]
            if not rows:
                continue
            used = sum(1 for r in rows if r["n_calls"])
            revised = sum(1 for r in rows if r["puts"] >= 2)
            print("%-4s %-8s %5d %5d %5.0f%% %9.2f %9d %4d/%-3d %6.1f" % (
                condition, kind, len(rows), used, 100 * used / len(rows), sum(r["n_calls"] for r in rows) / len(rows),
                revised, sum(1 for r in rows if r["passed"]), len(rows), sum(r["seconds"] for r in rows) / len(rows)))
    errors = [r for r in records if "error" in r]
    if errors:
        print("%d runs ended in an error (not counted above)" % len(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--gateway", default=str(ROOT / "build" / "moirai"))
    parser.add_argument("--reflection", default=str(ROOT / "build" / "moirai-reflection"))
    parser.add_argument("--prefix", default=os.path.expanduser("~/.moirae"))
    parser.add_argument("--out", required=True, help="append one JSON line per run to this file")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0, help="sent, but the gateway ignores it")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--task", action="append", help="only the named task (repeatable)")
    args = parser.parse_args()
    records = []
    with tempfile.TemporaryDirectory(prefix="moirai-probe-") as directory:
        work = Path(directory)
        os.chmod(work, 0o700)
        try:
            config = base_config(args.gateway, args.prefix, work)
            state = work / "reflection.json"
            config["mcp_servers"] = {"reflection": {
                "command": args.reflection, "args": ["--state-file", str(state)], "env": {},
                "allowed_tools": ["reflection_scratchpad"], "timeout": 30}}
            config["models"]["granite"]["mcp_orchestration"] = {
                "tools": ["reflection/reflection_scratchpad"], "max_rounds": 8}
            system_file = work / "system.txt"
            os.environ["MOIRAI_DEFAULT_SYSTEM_FILE"] = str(system_file)
            gateway = Gateway(args.gateway, config, work)
            events = Events(gateway)
            try:
                for repeat in range(args.repeats):
                    for task in TASKS:
                        if args.task and task[0] not in args.task:
                            continue
                        for condition in args.conditions:
                            record = one_run(gateway, events, state, system_file, condition, task, args.temperature)
                            record["repeat"] = repeat
                            records.append(record)
                            with open(args.out, "a") as sink:
                                sink.write(json.dumps(dict(record, model=MODEL)) + "\n")
                            print("%d %-4s %-22s %-5s calls=%d puts=%d %5.1fs%s" % (
                                repeat, condition, task[0], "pass" if record["passed"] else "FAIL", record["n_calls"],
                                record["puts"], record["seconds"], "  ERROR " + record["error"][:80]
                                if "error" in record else ""), flush=True)
            finally:
                events.close()
                gateway.stop()
        finally:
            remove_engine_sessions(work, args.prefix)
    summarize(records)


if __name__ == "__main__":
    main()
