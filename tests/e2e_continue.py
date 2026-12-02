"""Live evaluation of a Moirai model with the Continue CLI (client-owned tool calls).

Starts the selected gateway with a model configuration and the matching proxy, then runs a fixed set of
prompts through `cn` in headless read-only mode, each in a fresh workspace, and
records one JSON line per case. A case passes when the answer is right and the
Continue session shows the expected tool use (or none, for the control case).
Needs the real model assets and network access the first time `npx` fetches the
pinned Continue CLI, so it is run by hand:

    python3 tests/e2e_continue.py --gateway-config moirai.rwkv7.json --model rwkv7-1.5b-fp16 \\
        --env MOIRAE_RWKV7_WEIGHTS=/path/to/weights.aot --env MOIRAE_RWKV7_METALLIB=/path/to/x.metallib
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTINUE = "@continuedev/cli@1.5.47"

# (name, files to create, prompt, expected tool name or None, check on the answer)
CASES = [
    ("read_secret", {"notes.txt": "The secret word is MARIGOLD.\n"},
     "Use the Read tool to read notes.txt and tell me the secret word.", "Read",
     lambda answer: "marigold" in answer.lower()),
    ("read_number", {"settings.txt": "listen_port=4711\nmode=fast\n"},
     "Use the Read tool to read settings.txt and tell me the listen_port value.", "Read",
     lambda answer: "4711" in answer),
    ("no_tool_needed", {},
     "What is 2 plus 2? Answer with just the number.", None,
     lambda answer: "4" in answer),
]


def tool_calls(sessions):
    """Names of the tools the newest Continue session called."""
    files = sorted((p for p in sessions.glob("*.json") if p.name != "sessions.json"),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    names = []
    for item in json.loads(files[-1].read_text()).get("history", []):
        for call in (item.get("message") or {}).get("toolCalls") or []:
            names.append(call["function"]["name"])
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--gateway-config", required=True, help="Moirai JSON configuration to serve")
    parser.add_argument("--model", required=True, help="model name in that configuration")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE for the gateway process")
    parser.add_argument("--gateway", choices=("python", "c"), default="python",
                        help="which gateway to serve with (the C one is build/moirai)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", help="append one JSON line per case to this file")
    parser.add_argument("--timeout", type=int, default=280)
    args = parser.parse_args()
    config = json.loads(Path(args.gateway_config).expanduser().read_text())
    port = config.get("port", 8888)    # the proxy's, which reads the same configuration
    env = dict(os.environ, **dict(item.split("=", 1) for item in args.env))
    results = []
    with tempfile.TemporaryDirectory(prefix="moirai-continue-") as directory:
        work = Path(directory)
        home = work / "continue-home"
        (work / "continue.yaml").write_text(
            "name: Moirai evaluation\nversion: 1.0.0\nschema: v1\nmodels:\n"
            "  - name: %s\n    provider: openai\n    model: %s\n"
            "    apiBase: http://127.0.0.1:%d/v1\n    apiKey: not-needed\n"
            "    capabilities:\n      - tool_use\n    roles:\n      - chat\n" % (args.model, args.model, port))
        launch = [sys.executable, "-m", "moirai"] if args.gateway == "python" else [str(ROOT / "build" / "moirai")]
        socket_path = os.path.join(directory, "g.sock")
        gateway = subprocess.Popen(launch + ["--config", args.gateway_config, "--socket", socket_path],
                                   cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proxy_command = ([str(ROOT / "build" / "moirai-proxy")] if args.gateway == "c"
                         else [sys.executable, "-m", "moirai.proxy"])
        proxy = subprocess.Popen(proxy_command + ["--config", args.gateway_config,
                                                   "--socket", socket_path, "--port", str(port)],
                                 cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise SystemExit("gateway did not start")
            for name, files, prompt, expected_tool, check in CASES:
                for attempt in range(args.repeat):
                    workspace = work / ("%s-%d" % (name, attempt))
                    workspace.mkdir()
                    for filename, text in files.items():
                        (workspace / filename).write_text(text)
                    shutil.rmtree(home, ignore_errors=True)
                    started = time.monotonic()
                    record = {"case": name, "attempt": attempt, "model": args.model}
                    run = subprocess.run(
                        ["npx", "--yes", CONTINUE, "--config", str(work / "continue.yaml"), "--readonly",
                         "--allow", "Read", "-p", prompt],
                        cwd=workspace, env=dict(env, CONTINUE_GLOBAL_DIR=str(home)),
                        capture_output=True, text=True, timeout=args.timeout)
                    answer = run.stdout.strip()
                    calls = tool_calls(home / "sessions")
                    checks = {"answer": bool(check(answer)),
                              "tools": calls is not None and (
                                  expected_tool in calls if expected_tool else not calls)}
                    record.update(answer=answer[-300:], tool_calls=calls, checks=checks,
                                  passed=all(checks.values()), exit_code=run.returncode,
                                  seconds=round(time.monotonic() - started, 1))
                    results.append(record)
                    print("%-16s %s  %5.1fs  %s" % (name, "PASS" if record["passed"] else "FAIL",
                                                    record["seconds"], json.dumps(checks)), flush=True)
                    if args.output:
                        with open(args.output, "a") as sink:
                            sink.write(json.dumps(record) + "\n")
        finally:
            proxy.terminate()
            proxy.wait(timeout=60)
            gateway.terminate()
            gateway.wait(timeout=60)
    passed = sum(r["passed"] for r in results)
    print("%d of %d cases passed" % (passed, len(results)))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
