"""Read-only macOS process and system memory-resource sampling."""
from __future__ import annotations

import os
import re
import subprocess


FREE_PERCENT = re.compile(r"System-wide memory free percentage:\s+(\d+)%", re.ASCII)


def system_memory():
    forced = os.environ.get("MOIRAI_LIFECYCLE_FORCE_PRESSURE")    # a test hook: "1" is critical, "0" is normal
    if forced in ("0", "1"):
        return {"free_percent": 3, "level": "critical"} if forced == "1" else {"free_percent": 60, "level": "normal"}
    result = subprocess.run(
        ["memory_pressure", "-Q"], capture_output=True, text=True,
        timeout=5, check=True)
    match = FREE_PERCENT.search(result.stdout)
    if match is None:
        raise RuntimeError("memory_pressure did not report free percentage")
    free_percent = int(match.group(1))
    if free_percent <= 5:
        level = "critical"
    elif free_percent <= 15:
        level = "warning"
    else:
        level = "normal"
    return {"free_percent": free_percent, "level": level}


def process_resources(pid):
    if type(pid) is not int or pid <= 0:
        raise ValueError("PID must be a positive integer")
    result = subprocess.run(
        ["ps", "-o", "pid=,pcpu=,rss=,", "-p", str(pid)],
        capture_output=True, text=True, timeout=5)
    if result.returncode == 1:
        return None
    if result.returncode:
        raise RuntimeError("could not sample process %d: %s" % (
            pid, result.stderr.strip()))
    fields = result.stdout.split()
    if len(fields) != 3 or int(fields[0]) != pid:
        raise RuntimeError("unexpected ps output for process %d" % pid)
    return {
        "pid": pid,
        "cpu_percent": float(fields[1]),
        "rss_kib": int(fields[2]),
    }
