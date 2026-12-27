"""Installed-tree acceptance smoke for Qwen3.8 Q4_K_M.

The suite must already be installed under --home (or $MYTH_OF_ER_HOME), and that
tree must contain the Qwen3.8 Q4_K_M AOT weights. This is intentionally not part
of `make test`: it starts a real Metal model.

    python3 tests/e2e_qwen3_8_installed.py --home /Users/young/myth-of-er
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "ananke" / "tools" / "ananke_dash.py"
MODEL = "qwen3.8-27b-q4_k_m"


class AcceptanceError(RuntimeError):
    pass


def run(command, *, env, input_text=None, timeout=60):
    completed = subprocess.run(command, cwd=ROOT, env=env, input=input_text, text=True,
                               capture_output=True, timeout=timeout)
    if completed.returncode:
        raise AcceptanceError(
            "%s failed (%d): %s%s"
            % (" ".join(str(part) for part in command), completed.returncode,
               completed.stderr.strip(), completed.stdout.strip()))
    return completed.stdout


def dashboard(env, *arguments, timeout=60):
    return run([sys.executable, str(DASHBOARD), *arguments], env=env, timeout=timeout)


def dashboard_json(env, *arguments):
    return json.loads(dashboard(env, *arguments, "--json"))


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def http(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data, {"Content-Type": "application/json"} if data is not None else {})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read(), time.monotonic() - started
    except urllib.error.HTTPError as error:
        try:
            raise AcceptanceError("%s returned %d: %s" % (
                url, error.code, error.read().decode("utf-8", "replace"))) from None
        finally:
            error.close()
    except (OSError, TimeoutError, urllib.error.URLError) as error:
        raise AcceptanceError("%s could not be reached: %s" % (url, error)) from None


def post(base, payload, timeout=600):
    status, headers, body, seconds = http(base + "/v1/chat/completions", payload, timeout)
    if status != 200:
        raise AcceptanceError("chat returned HTTP %d" % status)
    return json.loads(body), {key.lower(): value for key, value in headers.items()}, seconds


def stream(base, payload, timeout=600):
    status, headers, body, seconds = http(base + "/v1/chat/completions", payload, timeout)
    if status != 200:
        raise AcceptanceError("stream returned HTTP %d" % status)
    chunks = []
    text = body.decode()
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        value = line[6:]
        if value != "[DONE]":
            chunks.append(json.loads(value))
    content = "".join(
        choice["delta"].get("content", "")
        for chunk in chunks
        for choice in chunk.get("choices", []))
    return content, {key.lower(): value for key, value in headers.items()}, chunks, seconds


def require(condition, message):
    if not condition:
        raise AcceptanceError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--home", type=Path, default=Path(os.environ["MYTH_OF_ER_HOME"])
                        if os.environ.get("MYTH_OF_ER_HOME") else None,
                        help="suite home (default: $MYTH_OF_ER_HOME)")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--proxy-port", type=int, help="fixed proxy port (default: choose an unused loopback port)")
    parser.add_argument("--timeout", type=float, default=600, help="gateway request timeout")
    args = parser.parse_args()
    if args.home is None or not args.home.is_absolute():
        parser.error("--home or $MYTH_OF_ER_HOME must name an absolute path")
    home = args.home.resolve()
    moirae = home / ".moirae"
    moirai = home / ".moirai"
    binaries = moirai / "bin"
    for path in (binaries / "moirai", binaries / "moirai-chat", binaries / "moirai-proxy",
                 moirae / "bin" / "qwen3.8-27b" / "q4_k_m" / "qwen3_5_weights_aot.bin",
                 moirae / "bin" / "qwen3.8-27b" / "qwen_vocab_aot.bin"):
        require(path.exists(), "the installed tree is missing %s; run make install and install %s first"
                % (path, args.model))

    env = dict(os.environ, MYTH_OF_ER_HOME=str(home), MOIRAE_PATH=str(moirae),
               MOIRAI_PATH=str(moirai), PYTHONDONTWRITEBYTECODE="1")
    running = dashboard_json(env, "gateways", "default")
    proxies = dashboard_json(env, "proxies", "default")
    require(not running and not proxies, "stop the existing gateway/proxy before running this smoke")
    settings = dashboard_json(env, "settings", "default")
    old_proxy_port = settings["proxy_port"]
    port = args.proxy_port or free_port()
    started = False
    summary = {"home": str(home), "model": args.model, "proxy_port": port, "steps": []}

    def passed(name, **fields):
        summary["steps"].append({"name": name, "status": "passed", **fields})
        print("[PASS] %s%s" % (name, " " + json.dumps(fields, sort_keys=True) if fields else ""), flush=True)

    try:
        dashboard(env, "proxy", "default", str(port))
        started = True
        started_info = dashboard_json(env, "start", "default")
        require(started_info["ready"], "the dashboard says the gateway is not ready")
        started_proxy = started_info.get("proxy")
        require(started_proxy is not None and started_proxy.get("ready"),
                "the dashboard did not start a ready proxy: %s" % started_info.get("proxy_error"))
        base = started_info["proxy"]["url"]
        passed("dashboard start", gateway_pid=started_info["pid"], proxy_pid=started_info["proxy"]["pid"])

        status, _, body, _ = http(base + "/health")
        require(status == 200 and json.loads(body).get("status") == "ok", "proxy health failed")
        _, _, models, _ = http(base + "/v1/models")
        model_ids = [entry["id"] for entry in json.loads(models)["data"]]
        require(args.model in model_ids, "the proxy does not advertise %s" % args.model)
        passed("health and models")

        transcript = [{"role": "user", "content": "Reply with exactly ACCEPTANCE_OK and nothing else."}]
        first, headers, seconds = post(base, {
            "model": args.model, "moirai_session_id": "new", "messages": transcript,
            "enable_thinking": False, "stream": False},
            args.timeout)
        text = first["choices"][0]["message"]["content"].strip()
        session = first.get("moirai_session_id") or headers.get("x-moirai-session-id")
        require("ACCEPTANCE_OK" in text and session, "the first managed OpenAI turn did not return an ID and reply")
        transcript += [{"role": "assistant", "content": text}]
        passed("first completion", session=session, seconds=round(seconds, 3))

        transcript += [{"role": "user", "content": "What is 6 times 7? Reply with digits only."}]
        reply, stream_headers, chunks, seconds = stream(base, {
            "model": args.model, "moirai_session_id": session,
            "messages": transcript[-1:], "enable_thinking": False, "stream": True},
            args.timeout)
        require(reply.strip() == "42", "the streaming follow-up was %r, not 42" % reply.strip())
        require(stream_headers.get("x-moirai-session-id") == session, "the managed mapping changed conversations")
        require(chunks[-1]["choices"][0].get("finish_reason") == "stop", "the stream did not finish normally")
        passed("managed streaming follow-up", seconds=round(seconds, 3), chunks=len(chunks))

        dashboard(env, "stop", "default")
        started = False
        require(not dashboard_json(env, "gateways", "default"), "the gateway remains after stop")
        require(not dashboard_json(env, "proxies", "default"), "the proxy remains after stop")
        passed("clean stop before restart")

        restart_port = free_port()
        while restart_port == port:
            restart_port = free_port()
        dashboard(env, "proxy", "default", str(restart_port))
        started = True
        restarted = dashboard_json(env, "start", "default")
        restarted_proxy = restarted.get("proxy")
        require(restarted_proxy is not None and restarted_proxy.get("ready"),
                "the proxy was not ready after restart: %s" % restarted.get("proxy_error"))
        passed("dashboard restart", gateway_pid=restarted["pid"], proxy_pid=restarted["proxy"]["pid"])

        resumed, _, seconds = post(restarted["proxy"]["url"], {
            "model": args.model, "moirai_session_id": session,
            "messages": [{"role": "user", "content": "What is 9 times 9? Reply with digits only."}],
            "enable_thinking": False, "stream": False}, args.timeout)
        require(resumed["choices"][0]["message"]["content"].strip() == "81", "the resumed conversation answered incorrectly")
        require(resumed.get("moirai_session_id") == session, "resume changed the conversation ID")
        passed("restart and explicit resume", seconds=round(seconds, 3))

        listed = run([str(binaries / "moirai-chat"), "--list"], env=env)
        require(session in listed, "moirai-chat did not list the resumed conversation")
        chat = run(
            [str(binaries / "moirai-chat"), "--resume", session, "--no-think", "--no-events"],
            env=env, input_text="What is 8 times 8? Reply with digits only.\n/quit\n", timeout=args.timeout)
        require("\n64\n" in chat or chat.rstrip().endswith("64"), "moirai-chat resume did not answer 64")
        passed("native moirai-chat list/resume")

        with tempfile.TemporaryDirectory(prefix="accept-", dir=home) as workspace:
            Path(workspace, "answer.txt").write_text("ACCEPTANCE_WORKSPACE_OK\n")
            tools = run(
                [str(binaries / "moirai-chat"), "--model", args.model, "--workspace", workspace,
                 "--no-think", "--no-events"],
                env=env,
                input_text="Read answer.txt and reply with only its contents.\n/quit\n",
                timeout=args.timeout)
        require("[read_file" in tools and "ACCEPTANCE_WORKSPACE_OK" in tools,
                "the workspace read_file round trip did not complete")
        passed("client-owned workspace read")
    finally:
        if started:
            try:
                dashboard(env, "stop", "default", timeout=60)
            except AcceptanceError:
                pass
        dashboard(env, "proxy", "default", "off" if old_proxy_port == 0 else str(old_proxy_port), timeout=60)

    require(not dashboard_json(env, "gateways", "default"), "a gateway is still running")
    require(not dashboard_json(env, "proxies", "default"), "a proxy is still running")
    passed("final clean shutdown")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AcceptanceError as error:
        print("ACCEPTANCE FAILED: %s" % error, file=sys.stderr)
        sys.exit(1)
