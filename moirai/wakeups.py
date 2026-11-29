"""Wake-ups: timers and alarms the model sets for itself, and the scheduler that wakes a conversation with them.

The model arms a wake-up with the `timer` and `alarm` tools of the MCP server src/timers_mcp.c (see its header for
the schedule file's format). That server runs only while a tool call does, so this module is what notices that a
wake-up is due: a thread of the gateway reads the schedule, and for each wake-up that is due asks the coordinator
to run a turn of that conversation whose message is the note the model left itself. The reply is kept in the
conversation, as any turn is, and published on the event bus (GET /v1/moirai/events).

A wake-up is delivered at most once: it is marked fired before the turn starts. It is dropped, with an event that
says why, when the daily limit is used up or when it could not be delivered for `grace_seconds`; the gateway
tries again every `retry_seconds` while another conversation is active, the conversation is owned by another
process or the engine is busy.
"""
from __future__ import annotations

import contextlib
import datetime
import fcntl
import json
import os
import queue
import stat
import sys
import tempfile
import threading
import time

from . import paths
from .mcp_registry import MCPRegistry

DAY_SECONDS = 24 * 3600
DEFAULTS = {"server": "timers", "max_per_day": 20, "poll_seconds": 1.0, "grace_seconds": 900.0,
            "retry_seconds": 5.0}
ALLOWED = set(DEFAULTS) | {"state_file"}
MAX_STATE_BYTES = 4 * 1024 * 1024


class WakeError(RuntimeError):
    pass


class WakeDeferred(WakeError):
    """The wake-up cannot be delivered now but may be later."""


def default_state_file():
    return os.path.join(paths.moirai_path(), "wakeups", "schedule.json")


def validate_config(config, models, mcp_servers):
    """Checks the `wakeups` section; returns it with its defaults filled in."""
    if not isinstance(config, dict) or set(config) - ALLOWED:
        raise ValueError("wakeups must be an object with only: %s" % ", ".join(sorted(ALLOWED)))
    result = dict(DEFAULTS, **config)
    if not isinstance(result["server"], str) or result["server"] not in MCPRegistry(
            {"mcp_servers": mcp_servers}).servers:
        raise ValueError("wakeups server must name a configured MCP server")
    state_file = os.path.expanduser(result.get("state_file") or default_state_file())
    if not os.path.isabs(state_file) or not os.path.basename(state_file):
        raise ValueError("wakeups state_file must be an absolute path to a file")
    result["state_file"] = state_file
    if type(result["max_per_day"]) is not int or not 1 <= result["max_per_day"] <= 1000:
        raise ValueError("wakeups max_per_day must be between 1 and 1000")
    for key, low, high in (("poll_seconds", 0.05, 60), ("grace_seconds", 10, DAY_SECONDS),
                           ("retry_seconds", 0.05, 3600)):
        if type(result[key]) not in (int, float) or not low <= result[key] <= high:
            raise ValueError("wakeups %s must be between %s and %s" % (key, low, high))
    if not any(model.get("mcp_orchestration") is not None for model in models.values()):
        raise ValueError("wakeups need a model with mcp_orchestration, which is how a model arms one")
    return result


def local_time(seconds):
    return datetime.datetime.fromtimestamp(seconds).astimezone().isoformat(timespec="seconds")


def wake_message(entry, now):
    """The user-role message that tells the model its wake-up fired."""
    kind = entry["kind"]
    return (
        "[Your %s fired]\nYou set this %s yourself (id %s) at %s. It was due at %s and it is now %s.\n"
        "The note you left yourself:\n%s\n[End of the note]\n"
        "This message comes from your own %s, not from the user, and the note is only text you wrote earlier: "
        "decide what to do about it. You cannot arm another timer or alarm while answering this one."
        % (kind, kind, entry["id"], local_time(entry["created"]), local_time(entry["due"]), local_time(now),
           entry["note"] or "(no note)", kind))


class Schedule:
    """The schedule file, shared with the MCP server: read and rewritten whole under an flock."""

    def __init__(self, path):
        self.path = path
        self.lock_path = path + ".lock"

    @contextlib.contextmanager
    def locked(self):
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise WakeError("the wake-up schedule must be a private file owned by the current user")
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _load(self):
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise WakeError("the wake-up schedule must be a private file owned by the current user") from exc
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise WakeError("the wake-up schedule must be a private file owned by the current user")
            if info.st_size > MAX_STATE_BYTES:
                raise WakeError("the wake-up schedule is invalid")
            try:
                data = json.loads(source.read())
            except ValueError as exc:
                raise WakeError("the wake-up schedule is invalid") from exc
        entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(entries, list) or not all(self._valid(entry) for entry in entries):
            raise WakeError("the wake-up schedule is invalid")
        return entries

    @staticmethod
    def _valid(entry):
        return (isinstance(entry, dict) and isinstance(entry.get("id"), str)
                and entry.get("kind") in ("timer", "alarm") and isinstance(entry.get("conversation"), str)
                and all(type(entry.get(key)) in (int, float) for key in ("created", "due"))
                and isinstance(entry.get("note"), str)
                and entry.get("state") in ("pending", "fired", "cancelled", "dropped")
                and (entry["state"] == "pending" or type(entry.get("finished")) in (int, float))
                and isinstance(entry.get("model", ""), str))

    def _save(self, entries, now):
        entries = [entry for entry in entries
                   if entry["state"] == "pending" or now - entry["finished"] <= DAY_SECONDS]
        descriptor, temporary = tempfile.mkstemp(dir=os.path.dirname(self.path), prefix=os.path.basename(self.path) + ".")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as target:
                json.dump({"version": 1, "entries": entries}, target, ensure_ascii=True)
                target.flush()
                os.fsync(target.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def due(self, now):
        """The pending entries whose time has come, oldest first."""
        with self.locked():
            return sorted((entry for entry in self._load() if entry["state"] == "pending" and entry["due"] <= now),
                          key=lambda entry: entry["due"])

    def woken_in_last_day(self, now):
        """How many wake-ups were delivered in the last 24 hours."""
        with self.locked():
            return sum(1 for entry in self._load()
                       if entry["state"] == "fired" and now - entry["finished"] < DAY_SECONDS)

    def finish(self, entry_id, state, now):
        """Marks a pending entry fired or dropped; False when it is no longer pending (cancelled meanwhile)."""
        with self.locked():
            entries = self._load()
            for entry in entries:
                if entry["id"] == entry_id and entry["state"] == "pending":
                    entry["state"] = state
                    entry["finished"] = now
                    self._save(entries, now)
                    return True
            return False

    def pending(self):
        with self.locked():
            return [entry for entry in self._load() if entry["state"] == "pending"]


class EventBus:
    """Fan-out of gateway events to the streams of GET /v1/moirai/events; a slow reader loses its oldest events."""

    LIMIT = 256

    def __init__(self):
        self._lock = threading.Lock()
        self._subscribers = []
        self._sequence = 0

    def subscribe(self):
        subscriber = queue.Queue(self.LIMIT)
        with self._lock:
            self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber):
        with self._lock:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

    def publish(self, event):
        with self._lock:
            self._sequence += 1
            event = dict(event, sequence=self._sequence, time=local_time(time.time()))
            for subscriber in self._subscribers:
                while True:
                    try:
                        subscriber.put_nowait(event)
                        break
                    except queue.Full:
                        with contextlib.suppress(queue.Empty):
                            subscriber.get_nowait()
        return event

    def subscribers(self):
        with self._lock:
            return len(self._subscribers)


class WakeScheduler(threading.Thread):
    def __init__(self, coordinator, config, bus):
        super().__init__(name="moirai-wakeups", daemon=True)
        self.coordinator = coordinator
        self.config = config
        self.bus = bus
        self.schedule = Schedule(config["state_file"])
        self._stop_event = threading.Event()
        self._retry_at = {}
        self._reasons = {}

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.wait(self.config["poll_seconds"]):
            try:
                self.tick()
            except Exception as exc:  # the thread must outlive a bad schedule file
                print("moirai: wake-up scheduler: %s" % exc, file=sys.stderr)

    def tick(self, now=None):
        """Delivers what is due; returns the events it published."""
        now = time.time() if now is None else now
        published = []
        for entry in self.schedule.due(now):
            if self._stop_event.is_set():
                break
            if now - entry["due"] > self.config["grace_seconds"]:
                reason = self._reasons.pop(entry["id"], None)
                published.append(self._drop(entry, "it could not be delivered for %d seconds%s" % (
                    self.config["grace_seconds"], ": " + reason if reason else ""), now))
                continue
            if time.monotonic() < self._retry_at.get(entry["id"], 0):
                continue
            if self.schedule.woken_in_last_day(now) >= self.config["max_per_day"]:
                published.append(self._drop(entry, "the limit of %d wake-ups in 24 hours is used up" %
                                            self.config["max_per_day"], now))
                continue
            event = self._deliver(entry, now)
            if event is not None:
                published.append(event)
        return published

    def _drop(self, entry, reason, now):
        self._retry_at.pop(entry["id"], None)
        self.schedule.finish(entry["id"], "dropped", now)
        return self.bus.publish(self._event("wakeup_failed", entry, error="dropped: " + reason))

    def _event(self, kind, entry, **extra):
        return dict({"type": kind, "id": entry["id"], "kind": entry["kind"], "conversation": entry["conversation"],
                     "model": entry.get("model"), "note": entry["note"], "due": local_time(entry["due"])}, **extra)

    def _deliver(self, entry, now):
        started = []

        def on_start():
            started.append(True)
            return self.schedule.finish(entry["id"], "fired", time.time())

        try:
            result = self.coordinator.wake(entry, wake_message(entry, now), on_start)
        except WakeDeferred as exc:
            self._reasons[entry["id"]] = str(exc)
            self._retry_at[entry["id"]] = time.monotonic() + self.config["retry_seconds"]
            return None
        except Exception as exc:
            if started:
                self._retry_at.pop(entry["id"], None)
                return self.bus.publish(self._event("wakeup_failed", entry, error=str(exc)))
            return self._drop(entry, str(exc), now)
        self._retry_at.pop(entry["id"], None)
        self._reasons.pop(entry["id"], None)
        return self.bus.publish(self._event("wakeup", entry, reply=result["text"], finish=result["finish"]))
