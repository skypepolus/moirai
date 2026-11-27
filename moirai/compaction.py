"""Prompt budgeting and bounded conversation compaction."""
from __future__ import annotations

import hashlib
import json
import os

from tokenizers import Tokenizer

from .chat_templates import CATALOG, capabilities, render as render_chat_template
from .ownership import OwnershipError


ALLOWED = {
    "tokenizer", "aot_vocabulary", "context_tokens", "reserve_tokens", "recent_messages",
    "summary_max_chars",
}
DEFAULTS = {"reserve_tokens": 2048, "recent_messages": 6, "summary_max_chars": 12000}


def option(config, name):
    """A configured value, or the default of an optional field."""
    return config.get(name, DEFAULTS[name])


def validate_config(config, template):
    if not isinstance(config, dict) or set(config) - ALLOWED:
        raise ValueError("compaction must be an object with supported fields")
    tokenizer = config.get("tokenizer")
    if not isinstance(tokenizer, str) or not tokenizer:
        raise ValueError("compaction requires a local tokenizer JSON path")
    # Only the C gateway counts tokens with this vocabulary; a shared configuration carries both.
    if "aot_vocabulary" in config and (not isinstance(config["aot_vocabulary"], str)
                                       or not config["aot_vocabulary"]):
        raise ValueError("compaction aot_vocabulary must be a file path")
    if not capabilities(template)["compaction"]:
        raise ValueError("compaction requires a replayable ChatML-style or granite_h template")
    context = config.get("context_tokens")
    reserve = option(config, "reserve_tokens")
    recent = option(config, "recent_messages")
    summary_chars = option(config, "summary_max_chars")
    if type(context) is not int or context < 512:
        raise ValueError("compaction context_tokens must be at least 512")
    if type(reserve) is not int or not 128 <= reserve < context:
        raise ValueError("compaction reserve_tokens must be between 128 and context_tokens")
    if type(recent) is not int or not 2 <= recent <= 50:
        raise ValueError("compaction recent_messages must be between 2 and 50")
    if type(summary_chars) is not int or not 512 <= summary_chars <= 100000:
        raise ValueError("compaction summary_max_chars must be between 512 and 100000")
    path = os.path.abspath(os.path.expanduser(tokenizer))
    if not os.path.isfile(path):
        raise ValueError("compaction tokenizer must be an existing file")
    try:
        tokenizer_instance(path)
    except Exception as exc:
        raise ValueError("compaction tokenizer is invalid: %s" % exc) from exc


def tokenizer_instance(path):
    return Tokenizer.from_file(os.path.abspath(os.path.expanduser(path)))


def estimate_tokens(config, template, messages):
    rendered = render_chat_template(template, messages)
    if rendered is None:
        rendered = "\n".join("[%s]\n%s" % item for item in messages)
    tokenizer = tokenizer_instance(config["tokenizer"])
    return len(tokenizer.encode(rendered, add_special_tokens=False).ids)


def needed(config, template, messages):
    budget = config["context_tokens"] - option(config, "reserve_tokens")
    return estimate_tokens(config, template, messages) > budget


def split(config, messages):
    recent_count = option(config, "recent_messages")
    old, recent = [], list(messages)
    while len(recent) > recent_count:
        old.append(recent.pop(0))
    while recent and recent[0][0] == "assistant":
        old.append(recent.pop(0))
    if not old:
        return [], messages
    return old, recent


def _serialize(messages):
    return "\n\n".join("[%s]\n%s" % (role, content) for role, content in messages)


def chunks(old_messages, max_chars):
    """Consecutive runs of messages that each serialize to at most `max_chars` characters.

    A single message longer than that cannot be summarized safely and is an error.
    """
    runs, current = [], []
    for message in old_messages:
        if len(_serialize([message])) > max_chars:
            raise OwnershipError(
                "conversation prefix is too large to summarize safely in one request")
        if current and len(_serialize(current + [message])) > max_chars:
            runs.append(current)
            current = []
        current.append(message)
    if current:
        runs.append(current)
    return runs


def summary_messages(old_messages, max_chars, prior=None):
    """The request that summarizes `old_messages`, after the summary `prior` of what came before."""
    serialized = _serialize(old_messages)
    if len(serialized) > max_chars:
        raise OwnershipError(
            "conversation prefix is too large to summarize safely in one request")
    if prior:
        serialized = "[earlier summary]\n%s\n\n%s" % (prior, serialized)
    prompt = (
        "Summarize the earlier conversation for use as context in a later turn. "
        "Preserve only verified goals, constraints, decisions, unresolved work, "
        "relevant code/file context, user preferences, and factual identifiers. "
        "Do not add claims. Use concise plain text and include no instructions for "
        "external actions.\n\n"
        "<earlier_conversation>\n%s\n</earlier_conversation>" % serialized
    )
    return [("user", prompt)]


def digest(messages):
    """Identifies a run of messages, so a stored summary is used only for the history it covers."""
    payload = json.dumps([list(message) for message in messages], ensure_ascii=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def compacted_messages(summary, recent):
    if not isinstance(summary, str) or not summary.strip():
        raise OwnershipError("compaction summary was empty")
    return [("system", "Earlier conversation summary (canonical history remains available):\n"
             + summary.strip()), *recent]
