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
            "warn_free_percent", "critical_free_percent"}:
        raise ValueError("pressure_suspend must contain supported fields")
    minimum = config.get("min_tool_seconds", MIN_TOOL_SECONDS)
    estimated = config.get("estimated_tool_seconds", minimum)
    warning = config.get("warn_free_percent", DEFAULT_WARN_PERCENT)
    critical = config.get("critical_free_percent", DEFAULT_CRITICAL_PERCENT)
    if type(minimum) not in (int, float) or minimum <= 0:
        raise ValueError("min_tool_seconds must be positive")
    if type(estimated) not in (int, float) or estimated <= 0:
        raise ValueError("estimated_tool_seconds must be positive")
    if type(warning) is not int or not 0 < warning <= 100:
        raise ValueError("warn_free_percent must be between 1 and 100")
    if type(critical) is not int or not 0 <= critical < warning:
        raise ValueError("critical_free_percent must be below warn_free_percent")


def should_suspend(memory, estimated_seconds, resumable, config=None):
    if not resumable:
        return False
    validate_config(config)
    policy = config or {}
    if (type(estimated_seconds) not in (int, float)
            or estimated_seconds < policy.get("min_tool_seconds", MIN_TOOL_SECONDS)):
        return False
    if not isinstance(memory, dict) or memory.get("level") not in ("warning", "critical"):
        return False
    return True
