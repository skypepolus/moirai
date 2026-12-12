"""Fail if a fake Moirae backend or output frontend from this checkout remains."""

import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FAKE = ROOT / "fake_moirae.py"


def running_fixtures(output):
    found = []
    for line in output.splitlines():
        fields = line.lstrip().split(None, 1)
        if len(fields) != 2:
            continue
        try:
            argv = shlex.split(fields[1])
        except ValueError:
            continue
        if argv and argv[0] in ("er-state-worker", "er-native-client", "er-proxy-client"):
            # A live installation runs these binaries too; only fixture spawns (whose config or socket lives
            # under one of the fixture's temporary roots) are leaks.
            if any(prefix in " ".join(argv[1:]) for prefix in ("moirai-parity-", "moirai-paths-", "moirai-suite-")):
                found.append(int(fields[0]))
        if not argv or not Path(argv[0]).name.lower().startswith("python"):
            continue
        if "-m" in argv:
            module = argv.index("-m")
            if module + 1 < len(argv) and argv[module + 1] == "moirai":
                command = " ".join(argv[module + 2:])
                if "moirai-parity-" in command:
                    found.append(int(fields[0]))
                    continue
        for index in range(len(argv) - 1):
            if argv[index].startswith("/") and Path(argv[index]).resolve() == FAKE:
                role = argv[index + 1]
                if role in ("backend", "output"):
                    found.append(int(fields[0]))
                    break
    return sorted(set(found))


def main():
    result = subprocess.run(
        ["ps", "-u", str(os.getuid()), "-axo", "pid=,command="],
        check=True, capture_output=True, text=True)
    pids = running_fixtures(result.stdout)
    if pids:
        print("make test left Moirai processes running: %s" %
              " ".join(str(pid) for pid in pids), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
