"""Conservative eligibility policy for model suspension during tool calls."""
from __future__ import annotations


DEFAULT_WARN_PERCENT = 15
DEFAULT_CRITICAL_PERCENT = 5
MIN_TOOL_SECONDS = 10


def validate_config(config):
    if config is None:
        return
    if not isinstance(config, dict) or set(config) - {
            "min_tool_seconds", "estimated_tool_seconds",
            "warn_free_percent", "critical_free_percent", "client_tool_idle_seconds",
            "client_tool_stop_on_call", "client_tool_stop_on_every_turn"}:
        raise ValueError("pressure_suspend must contain supported fields")
    minimum = config.get("min_tool_seconds", MIN_TOOL_SECONDS)
    estimated = config.get("estimated_tool_seconds", minimum)
    warning = config.get("warn_free_percent", DEFAULT_WARN_PERCENT)
    critical = config.get("critical_free_percent", DEFAULT_CRITICAL_PERCENT)
    idle = config.get("client_tool_idle_seconds", 1)
    stop_on_call = config.get("client_tool_stop_on_call", False)
    if type(stop_on_call) is not bool:
        raise ValueError("client_tool_stop_on_call must be true or false")
    stop_on_every_turn = config.get("client_tool_stop_on_every_turn", False)
    if type(stop_on_every_turn) is not bool:
        raise ValueError("client_tool_stop_on_every_turn must be true or false")
    if type(idle) not in (int, float) or idle <= 0:
        raise ValueError("client_tool_idle_seconds must be positive")
    if type(minimum) not in (int, float) or minimum <= 0:
        raise ValueError("min_tool_seconds must be positive")
    if type(estimated) not in (int, float) or estimated <= 0:
        raise ValueError("estimated_tool_seconds must be positive")
    if type(warning) is not int or not 0 < warning <= 100:
        raise ValueError("warn_free_percent must be between 1 and 100")
    if type(critical) is not int or not 0 <= critical < warning:
        raise ValueError("critical_free_percent must be below warn_free_percent")


def under_pressure(memory):
    return isinstance(memory, dict) and memory.get("level") in ("warning", "critical")


def should_suspend(memory, estimated_seconds, resumable, config=None):
    if not resumable:
        return False
    validate_config(config)
    policy = config or {}
    if (type(estimated_seconds) not in (int, float)
            or estimated_seconds < policy.get("min_tool_seconds", MIN_TOOL_SECONDS)):
        return False
    return under_pressure(memory)
