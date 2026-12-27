"""Bounded child-process lifecycle and diagnostics."""
from __future__ import annotations

import json
import subprocess
import threading
import time

from . import resources


_registries = []
_registries_lock = threading.Lock()


class ProcessRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self._records = []
        self.label = None
        with _registries_lock:
            _registries.append(self)

    def set_label(self, label):
        self.label = label

    def register(self, role, process):
        if process is None:
            return process
        record = {
            "role": role,
            "pid": process.pid,
            "started_at": time.time(),
            "process": process,
        }
        with self._lock:
            self._records.append(record)
        return process

    def reap(self, process, timeout=10, terminate_timeout=10):
        if process is None:
            return True
        try:
            status = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=terminate_timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            clean = False
        else:
            clean = status == 0
        self._finish(process, status if "status" in locals() else process.returncode,
                     clean)
        return clean

    def _finish(self, process, status, clean):
        with self._lock:
            for record in self._records:
                if record["process"] is process:
                    record.update(finished_at=time.time(), status=status, clean=clean)
                    return

    def snapshot(self):
        with self._lock:
            records = []
            for record in self._records:
                process = record["process"]
                running = (process.poll() is None if hasattr(process, "poll")
                           else getattr(process, "returncode", None) is None)
                resource = None
                if running:
                    try:
                        resource = resources.process_resources(record["pid"])
                    except (OSError, RuntimeError, ValueError):
                        resource = None
                records.append({
                    "role": record["role"],
                    "pid": record["pid"],
                    "started_at": record["started_at"],
                    "finished_at": record.get("finished_at"),
                    "status": record.get("status"),
                    "clean": record.get("clean"),
                    "running": running,
                    "resource": resource,
                })
            return records

    def active(self):
        return [record for record in self.snapshot() if record["running"]]

    def reap_all(self, timeout=10, terminate_timeout=10):
        clean = True
        for record in self._records:
            if record["process"].poll() is None:
                if not self.reap(record["process"], timeout, terminate_timeout):
                    clean = False
        return clean

    def report(self):
        return json.dumps(self.snapshot(), sort_keys=True)


def global_snapshot():
    with _registries_lock:
        registries = list(_registries)
    result = []
    for registry in registries:
        for record in registry.snapshot():
            record["registry"] = registry.label
            result.append(record)
    return result


def active_global():
    return [record for record in global_snapshot() if record["running"]]
