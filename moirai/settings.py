"""Settings the ananke dashboard passes to a gateway in its environment.

* ``MOIRAI_DEFAULT_SYSTEM_FILE``: a UTF-8 text file whose content opens every new managed conversation that has no
  system message of its own, replacing the catalog's default. It is read when a conversation begins, so an edit
  applies to the next new conversation without restarting the gateway.
* ``MOIRAI_BUILTIN_MCP``: a comma-separated list of the built-in MCP servers that are on (``clock``, ``timers``,
  ``reflection``); the others are off. Unset leaves the configuration file alone. The servers are the programs
  ``moirai-<name>`` in ``$MOIRAI_PATH/bin`` (``make install``).

The C gateway reads the same variables the same way (src/settings.c); tests/test_settings_parity.py keeps them
equal.
"""
from __future__ import annotations

import os
import sys

from . import paths
from .chat_templates import capabilities

MAX_SYSTEM_BYTES = 64 * 1024
TRIM = " \t\r\n"
BUILTIN = ("clock", "timers", "reflection")
DEFAULT_ROUNDS = 4
WAKEUPS = {"server": "timers", "max_per_day": 20}


def default_system():
    """The dashboard's default system prompt, or None when there is none (or it cannot be used)."""
    path = os.environ.get("MOIRAI_DEFAULT_SYSTEM_FILE")
    if not path:
        return None
    try:
        with open(path, "rb") as source:
            data = source.read(MAX_SYSTEM_BYTES + 1)
        if len(data) > MAX_SYSTEM_BYTES:
            raise ValueError("larger than %d bytes" % MAX_SYSTEM_BYTES)
        text = data.decode("utf-8").strip(TRIM)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        sys.stderr.write("moirai: ignoring MOIRAI_DEFAULT_SYSTEM_FILE %s: %s\n" % (path, exc))
        return None
    return text or None


def enabled_builtins():
    """The names in MOIRAI_BUILTIN_MCP in the order of BUILTIN, or None when it is unset."""
    value = os.environ.get("MOIRAI_BUILTIN_MCP")
    if value is None:
        return None
    names = [part.strip(TRIM) for part in value.split(",") if part.strip(TRIM)]
    unknown = [name for name in names if name not in BUILTIN]
    if unknown:
        raise ValueError("MOIRAI_BUILTIN_MCP names unknown built-in servers: %s (known: %s)"
                         % (", ".join(unknown), ", ".join(BUILTIN)))
    return [name for name in BUILTIN if name in names]


def _server(name, binary_dir):
    command = os.path.join(binary_dir, "moirai-" + name)
    if not os.path.isfile(command) or not os.access(command, os.X_OK):
        raise ValueError("built-in MCP server %s is not installed: %s is missing (make build/moirai-%s, then make "
                         "install)" % (name, command, name))
    server = {"command": command, "args": [], "env": {}, "timeout": 20}
    if name == "reflection":
        server["args"] = ["--state-file", os.path.join(paths.moirai_path(), "reflection", "scratchpad.json")]
    server["allowed_tools"] = {"clock": ["clock"], "timers": ["timer", "alarm"],
                               "reflection": ["reflection_scratchpad"]}[name]
    return server


def _tools(name):
    return {"clock": ["clock/clock"], "timers": ["timers/timer", "timers/alarm"],
            "reflection": ["reflection/reflection_scratchpad"]}[name]


def apply_builtin_mcp(config):
    """Makes the built-in MCP servers in MOIRAI_BUILTIN_MCP, and only those, available; returns `config`."""
    enabled = enabled_builtins()
    if enabled is None:
        return config
    binary_dir = os.path.join(paths.moirai_path(), "bin")
    servers = config.setdefault("mcp_servers", {})
    off = [name for name in BUILTIN if name not in enabled]
    for name in off:
        servers.pop(name, None)
    for name in enabled:
        servers[name] = _server(name, binary_dir)
    chosen = [tool for name in enabled for tool in _tools(name)]
    gone = {tool for name in off for tool in _tools(name)}
    offered = False
    for model, model_config in config["models"].items():
        if not isinstance(model_config, dict):
            continue
        orchestration = model_config.get("mcp_orchestration")
        if isinstance(orchestration, dict):
            tools = [tool for tool in orchestration.get("tools", []) if tool not in gone]
        elif capabilities(model_config.get("chat_template", model))["mcp_orchestration"] and chosen:
            orchestration, tools = {"max_rounds": DEFAULT_ROUNDS}, []
        else:
            continue
        tools += [tool for tool in chosen if tool not in tools]
        if tools:
            model_config["mcp_orchestration"] = dict(orchestration, tools=tools)
            offered = True
        else:
            model_config.pop("mcp_orchestration", None)
    wakeups = config.get("wakeups")
    if "timers" in off and isinstance(wakeups, dict) and wakeups.get("server", "timers") == "timers":
        del config["wakeups"]
    elif "timers" in enabled and "wakeups" not in config and offered:
        config["wakeups"] = dict(WAKEUPS)
    return config
