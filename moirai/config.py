"""Strict, side-effect-free gateway configuration validation."""
from __future__ import annotations

import json
import os
import shutil

from . import paths
from .settings import apply_builtin_mcp
from .coordinator import Coordinator, REPLY_IDLE_SECONDS
from .mcp_cli import MCPCommandError
from .mcp_registry import MCPRegistry


MODEL_COMMANDS = (
    "session_create", "backend", "input_frontend", "output_frontend", "shutdown",
)


def load(path):
    with open(path, encoding="utf-8") as source:
        config = json.load(source)
    config = paths.expand_config(config)    # ~/.moirae and ~/.moirai under $MYTH_OF_ER_HOME, when it is set
    if isinstance(config, dict) and isinstance(config.get("models"), dict):
        apply_builtin_mcp(config)    # MOIRAI_BUILTIN_MCP, set by the dashboard; validated like the rest
    validate(config)
    return config


def validate(config):
    _validate_top_level(config)
    models = config["models"]
    for model, model_config in models.items():
        _validate_model(model, model_config)
    for key, default in (("session_root", paths.engine_session_root),
                         ("ownership_root", paths.ownership_session_root)):
        _validate_root(key, os.path.expanduser(config.get(key) or default()))
    _validate_mcp_servers(config)
    if "wakeups" in config:
        from .wakeups import validate_config as validate_wakeups
        config["wakeups"] = validate_wakeups(config["wakeups"], models, config.get("mcp_servers", {}))
    Coordinator(
        models, config.get("session_root"),
        config.get("ready_timeout", 900), config.get("reply_timeout", REPLY_IDLE_SECONDS),
        config.get("ownership_root"),
        config.get("mcp_servers", {}), config.get("queue_limit", 2),
        config.get("queue_wait", 30))
    return config


def _validate_top_level(config):
    if not isinstance(config, dict):
        raise ValueError("configuration must be a JSON object")
    models = config.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("models must be a non-empty object")
    for key in ("session_root", "ownership_root", "default_model", "socket"):
        if key in config and not isinstance(config[key], str):
            raise ValueError("%s must be a string" % key)
    # `host`, `port`, `allowed_origins` and `auth_token_env` belong to the proxy (moirai/proxy.py), which reads the same
    # file; the gateway has no network side and leaves them to it.
    for key in ("ready_timeout", "reply_timeout"):
        value = config.get(key, 1)
        if type(value) not in (int, float) or value <= 0:
            raise ValueError("%s must be positive" % key)
    queue_limit = config.get("queue_limit", 2)
    queue_wait = config.get("queue_wait", 30)
    if type(queue_limit) is not int or not 0 <= queue_limit <= 100:
        raise ValueError("queue_limit must be between 0 and 100")
    if type(queue_wait) not in (int, float) or queue_wait <= 0:
        raise ValueError("queue_wait must be positive")
    default = config.get("default_model")
    if default is not None and default not in models:
        raise ValueError("default_model is not configured")


def _validate_mcp_servers(config):
    try:
        registry = MCPRegistry(config)
    except MCPCommandError as exc:
        raise ValueError("mcp_servers configuration is invalid: %s" % exc) from exc
    for name, server in registry.servers.items():
        if server["cwd"] is not None and not os.path.isdir(server["cwd"]):
            raise ValueError("MCP server %s cwd is not an existing directory" % name)
        executable = server["command"]
        if os.path.sep in executable:
            if not os.path.isfile(executable) or not os.access(executable, os.X_OK):
                raise ValueError("MCP server %s executable is missing or not executable" % name)
        elif shutil.which(executable) is None:
            raise ValueError("MCP server %s executable is not on PATH" % name)


def _validate_model(model, config):
    if not isinstance(model, str) or not model:
        raise ValueError("model IDs must be non-empty strings")
    if not isinstance(config, dict):
        raise ValueError("model %s must be an object" % model)
    for role in MODEL_COMMANDS[:-1]:
        _validate_executable(config.get(role), "model %s %s" % (model, role))
    shutdown = config.get("shutdown")
    if shutdown is not None:
        _validate_executable(shutdown, "model %s shutdown" % model)


def _validate_executable(command, label):
    if isinstance(command, str):
        command = [command]
    if not isinstance(command, list) or not command or not all(
            isinstance(arg, str) and arg for arg in command):
        raise ValueError("%s must be an executable string or argv array" % label)
    executable = os.path.expanduser(command[0])
    if os.path.sep in executable:
        valid = os.path.isfile(executable) and os.access(executable, os.X_OK)
    else:
        valid = shutil.which(executable) is not None
    if not valid:
        raise ValueError("%s executable is missing or not executable" % label)


def _validate_root(name, path):
    current = path
    while not os.path.exists(current):
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    if not os.path.isdir(current) or not os.access(current, os.W_OK | os.X_OK):
        raise ValueError("%s has no writable, searchable parent" % name)
