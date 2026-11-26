#!/usr/bin/env python3
"""Repeatable synthetic benchmark for equivalent Python and C gateway paths."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_parity import GatewayFixture  # noqa: E402


def process_sample(pid):
    rss = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)],
        capture_output=True, text=True)
    threads = subprocess.run(
        ["ps", "-M", "-p", str(pid)],
        capture_output=True, text=True)
    try:
        rss_kib = int(rss.stdout.strip())
        thread_count = len([
            line for line in threads.stdout.splitlines()
            if line.strip()
        ]) - 1
    except (TypeError, ValueError):
        return {"rss_kib": None, "threads": None}
    return {"rss_kib": rss_kib, "threads": max(thread_count, 1)}


def request(url, payload):
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, body, {"Content-Type": "application/json"})
    started = time.monotonic_ns()
    with urllib.request.urlopen(request, timeout=30) as response:
        first = time.monotonic_ns()
        raw = response.read()
        ended = time.monotonic_ns()
    result = {
        "latency_ns": ended - started,
        "first_event_ns": first - started,
    }
    if raw.lstrip().startswith(b"{"):
        result["response"] = json.loads(raw)
    return result


def release(fixture, result):
    session_id = result.get("response", {}).get("moirai_session_id")
    if session_id:
        urllib.request.urlopen(urllib.request.Request(
            fixture.url + "/v1/moirai/sessions/" + session_id + "/release",
            b"{}", {"Content-Type": "application/json"}), timeout=30).close()


def workload(fixture, name, iteration):
    if name == "health":
        started = time.monotonic_ns()
        urllib.request.urlopen(fixture.url + "/health", timeout=30).read()
        return {"latency_ns": time.monotonic_ns() - started,
                "first_event_ns": time.monotonic_ns() - started}
    if name == "readiness":
        started = time.monotonic_ns()
        try:
            urllib.request.urlopen(fixture.url + "/ready", timeout=30).read()
        except urllib.error.HTTPError:
            pass
        ended = time.monotonic_ns()
        return {"latency_ns": ended - started,
                "first_event_ns": ended - started}
    if name == "stream":
        return request(fixture.url + "/v1/chat/completions", {
            "model": "fake",
            "messages": [{"role": "user", "content": "stream"}],
            "stream": True,
        })
    if name == "large":
        return request(fixture.url + "/v1/chat/completions", {
            "model": "fake",
            "messages": [{"role": "user", "content": "x" * 65536}],
        })
    if name == "reuse":
        payload = [{
            "role": "user", "content": "one %d" % iteration,
        }, {
            "role": "assistant", "content": "echo: one %d" % iteration,
        }, {
            "role": "user", "content": "two %d" % iteration,
        }]
        return request(fixture.url + "/v1/chat/completions", {
            "model": "fake", "messages": payload,
        })
    if name == "tool":
        return request(fixture.url + "/v1/chat/completions", {
            "model": "granite",
            "messages": [{"role": "user", "content": "inspect README"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }],
        })
    if name == "mcp":
        result = request(fixture.url + "/v1/chat/completions", {
            "model": "granite", "moirai_session_id": "new",
            "messages": [{"role": "user", "content": "use echo"}],
        })
        release(fixture, result)
        result.pop("response", None)
        return result
    if name == "history":
        result = request(fixture.url + "/v1/chat/completions", {
            "model": "granite", "moirai_session_id": "new",
            "messages": [{"role": "user", "content": "request history"}],
        })
        release(fixture, result)
        result.pop("response", None)
        return result
    if name == "disconnect":
        started = time.monotonic_ns()
        body = json.dumps({
            "model": "fake",
            "messages": [{"role": "user", "content": "disconnect"}],
            "stream": True,
        }).encode()
        req = urllib.request.Request(
            fixture.url + "/v1/chat/completions", body,
            {"Content-Type": "application/json"})
        response = urllib.request.urlopen(req, timeout=30)
        response.readline()
        response.close()
        for _ in range(100):
            try:
                metrics = json.load(urllib.request.urlopen(
                    fixture.url + "/v1/moirai/metrics", timeout=2))["metrics"]
                if not metrics.get("active_generations"):
                    break
            except Exception:
                pass
            time.sleep(0.05)
        ended = time.monotonic_ns()
        return {"latency_ns": ended - started,
                "first_event_ns": ended - started}
    return request(fixture.url + "/v1/chat/completions", {
        "model": "fake",
        "messages": [{"role": "user", "content": "turn %d" % iteration}],
    })


def metadata():
    def sysctl(name):
        return subprocess.run(
            ["sysctl", "-n", name], text=True, capture_output=True).stdout.strip()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "hw_model": sysctl("hw.model"),
        "cpu_brand": sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(sysctl("hw.memsize") or 0),
        "gateway_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            capture_output=True, check=True).stdout.strip(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", default="health,readiness,chat,stream,large")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    workloads = args.workloads.split(",")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    base = metadata()
    for implementation in ("python", "c"):
        for workload_name in workloads:
            env = {}
            if workload_name == "tool":
                env["FAKE_MOIRAE_CLIENT_TOOL"] = "1"
            elif workload_name == "mcp":
                env["FAKE_MOIRAE_MCP_TOOL"] = "1"
            elif workload_name == "history":
                env["FAKE_MOIRAE_HISTORY_TOOL"] = "1"
                env["MOIRAI_LIFECYCLE_FAKE_HISTORY"] = "1"
            fixture = GatewayFixture(
                implementation, env, mcp=workload_name == "mcp")
            if implementation == "c" and os.environ.get("MOIRAI_C_ALLOCATOR"):
                fixture.process.terminate()
                fixture.process.wait(timeout=30)
                allocator_env = dict(fixture.env)
                allocator_env["DYLD_INSERT_LIBRARIES"] = os.environ[
                    "MOIRAI_C_ALLOCATOR"]
                fixture.process = subprocess.Popen(
                    fixture.launch + [
                        "--config", str(fixture.config_path),
                        "--port", str(fixture.port)],
                    cwd=ROOT, env=allocator_env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                fixture._wait_ready()
            try:
                for index in range(args.warmup):
                    workload(fixture, workload_name, index)
                samples = []
                for index in range(args.runs):
                    timing = workload(fixture, workload_name, index)
                    timing.pop("response", None)
                    sample = dict(
                        base, implementation=implementation, workload=workload_name,
                        allocator=("proteus" if implementation == "c"
                                   and os.environ.get("MOIRAI_C_ALLOCATOR")
                                   else "system"),
                        iteration=index, **timing,
                        **process_sample(fixture.process.pid))
                    records.append(sample)
                    samples.append(timing["latency_ns"])
            finally:
                fixture.close()
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
    print("wrote %d samples to %s" % (len(records), output))


if __name__ == "__main__":
    main()
