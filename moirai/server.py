"""The Moirai gateway: it runs Moirae engines for the conversations of its clients and serves its own protocol
(NATIVE_PROTOCOL.md) on a Unix socket. It has no HTTP: an OpenAI-compatible server in front of it is the proxy
(`moirai.proxy`, installed as `moirai-proxy`), which is the program that listens on the network."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading

from .coordinator import Coordinator, REPLY_IDLE_SECONDS
from . import approvals, model_registry, settings
from .config import load as load_config


def _list_models(prefix):
    entries = model_registry.status(prefix)
    width = max(len(entry["id"]) for entry in entries)
    for entry in entries:
        features = ",".join(name for name, enabled in entry["capabilities"].items()
                            if enabled) or "chat"
        state = "installed" if entry["installed"] else "missing " + ", ".join(
            entry["missing"][:3]) + (" ..." if len(entry["missing"]) > 3 else "")
        print("%-*s  %-9s  %s  [%s]" % (width, entry["id"], entry["precision"],
                                        state, features))
    installed = sum(entry["installed"] for entry in entries)
    print("%d of %d models installed under %s" % (
        installed, len(entries), os.path.expanduser(prefix)), file=sys.stderr)
    return 0


def _discover(prefix):
    models = model_registry.discover(prefix)
    if not models:
        print("moirai: no installed models found under %s" % os.path.expanduser(prefix),
              file=sys.stderr)
        return 1
    print(json.dumps({
        "default_model": next(iter(models)),
        "session_root": prefix.rstrip("/") + "/session",
        "ready_timeout": 900, "reply_timeout": REPLY_IDLE_SECONDS,
        "models": models,
    }, indent=2, ensure_ascii=False))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moirai", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", help="JSON file; see moirai.example.json")
    parser.add_argument("--socket", metavar="PATH",
                        help="the Unix socket to serve the native protocol on (default: the configuration's `socket`, "
                             "else $MOIRAI_PATH/run/moirai.sock)")
    parser.add_argument("--check-config", action="store_true",
                        help="validate configuration without starting a model or server")
    parser.add_argument("--prefix",
                        help="Moirae install prefix used by --list-models and --discover "
                             "(default: $MOIRAE_PATH, else .moirae under $MYTH_OF_ER_HOME, else ~/.moirae)")
    parser.add_argument("--list-models", action="store_true",
                        help="show every supported model and what is installed")
    parser.add_argument("--discover", action="store_true",
                        help="print a configuration for the installed models and exit")
    parser.add_argument("--print-config", action="store_true",
                        help="print the configuration with MOIRAI_BUILTIN_MCP applied, as canonical JSON, and exit")
    args = parser.parse_args(argv)
    if args.list_models or args.discover:
        try:
            prefix = args.prefix or model_registry.default_prefix()
        except ValueError as exc:
            parser.error(str(exc))
        return _list_models(prefix) if args.list_models else _discover(prefix)
    if not args.config:
        parser.error("--config is required to run the gateway")
    if args.print_config:
        try:
            with open(args.config, encoding="utf-8") as source:
                config = json.load(source)
            if isinstance(config, dict) and isinstance(config.get("models"), dict):
                settings.apply_builtin_mcp(config)
        except (OSError, ValueError) as exc:
            parser.error("invalid configuration: %s" % exc)
        print(json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
        return 0
    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error("invalid configuration: %s" % exc)
    if args.check_config:
        print("configuration is valid: %s" % args.config)
        return 0
    from . import native as native_protocol
    from .wakeups import EventBus
    socket_path = args.socket or config.get("socket") or "default"
    socket_path = native_protocol.default_path() if socket_path == "default" else os.path.expanduser(socket_path)
    coordinator = Coordinator(
        config["models"], config.get("session_root"),
        config.get("ready_timeout", 900), config.get("reply_timeout", REPLY_IDLE_SECONDS),
        config.get("ownership_root"),
        config.get("mcp_servers", {}), config.get("queue_limit", 2),
        config.get("queue_wait", 30), config.get("wakeups"))
    events = EventBus()    # wake-ups and tool calls are published on the native `events.subscribe`
    registry = approvals.ApprovalRegistry(events.publish)
    coordinator.events = events
    scheduler = None
    if config.get("wakeups"):
        from .wakeups import WakeScheduler
        scheduler = WakeScheduler(coordinator, config["wakeups"], events)
    default_model = config.get("default_model") or next(iter(config["models"]))
    native = native_protocol.NativeServer(socket_path, coordinator, events, registry, default_model)
    try:
        native.start()
    except (OSError, ValueError) as exc:
        coordinator.close()
        parser.error("cannot serve the native protocol: %s" % exc)
    stopping = threading.Event()

    def stop(signum, frame):
        stopping.set()

    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
        print("moirai: native protocol on %s" % native.path, file=sys.stderr)
        if scheduler is not None:
            scheduler.start()
        while not stopping.wait(0.5):
            pass
    finally:
        try:
            if scheduler is not None:
                scheduler.stop()
            native.close()
            coordinator.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return 0
