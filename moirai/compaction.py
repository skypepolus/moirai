"""Prompt budgeting and bounded conversation compaction."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile

from tokenizers import Tokenizer

from . import images
from .chat_templates import CATALOG, REPLAY_STYLES, capabilities, render as render_chat_template
from .ownership import OwnershipError


ALLOWED = {
    "tokenizer", "aot_vocabulary", "context_tokens", "reserve_tokens", "recent_messages",
    "summary_max_chars", "summary_chunk_chars", "summary_in_session", "managed_only",
    "post_turn_fraction", "retrieval",
}
RETRIEVAL_DEFAULTS = {"provider": "native", "limit": 2, "mode": "hybrid", "min_score": 0.25}
RETRIEVAL_ALLOWED = {"model_dir", "provider", "native_bin", "native_weights", "limit", "mode", "min_score",
                     "per_turn"}
DEFAULTS = {"reserve_tokens": 2048, "recent_messages": 6, "summary_max_chars": 12000}
MAX_SUMMARY_CHARS = 400000
# The room the engine must keep for a summary request, besides the text to summarize and the summary before it.
SUMMARY_OVERHEAD_TOKENS = 4096


def option(config, name):
    """A configured value, or the default of an optional field."""
    if name == "summary_max_chars" and name not in config:
        context = config.get("context_tokens")
        if type(context) is int:
            return min(MAX_SUMMARY_CHARS, max(DEFAULTS[name], context // 4))
    return config.get(name, DEFAULTS[name])


def validate_config(config, template, transfer=False):
    """`transfer`: the options for seeding a model that never compacts a live session (see coordinator)."""
    if not isinstance(config, dict) or set(config) - ALLOWED:
        raise ValueError("compaction must be an object with supported fields")
    tokenizer = config.get("tokenizer")
    if not isinstance(tokenizer, str) or not tokenizer:
        raise ValueError("compaction requires a local tokenizer JSON path")
    # Only the C gateway counts tokens with this vocabulary; a shared configuration carries both.
    if "aot_vocabulary" in config and (not isinstance(config["aot_vocabulary"], str)
                                       or not config["aot_vocabulary"]):
        raise ValueError("compaction aot_vocabulary must be a file path")
    if transfer:
        if CATALOG.get(template, {}).get("style") not in REPLAY_STYLES:
            raise ValueError("transfer requires a replayable template")
    elif not capabilities(template)["compaction"]:
        raise ValueError(
            "compaction requires a replayable ChatML-style, granite_h, devstral, qwen3_5 or muse template")
    # Without context_tokens the engine's own limit, read from its session, is the context.
    context = config.get("context_tokens", 512)
    reserve = option(config, "reserve_tokens")
    recent = option(config, "recent_messages")
    summary_chars = option(config, "summary_max_chars")
    chunk_chars = config.get("summary_chunk_chars", summary_chars)
    if type(context) is not int or context < 512:
        raise ValueError("compaction context_tokens must be at least 512")
    if type(reserve) is not int or not 128 <= reserve or ("context_tokens" in config and reserve >= context):
        raise ValueError("compaction reserve_tokens must be between 128 and context_tokens")
    if type(recent) is not int or not 2 <= recent <= 50:
        raise ValueError("compaction recent_messages must be between 2 and 50")
    if type(summary_chars) is not int or not 512 <= summary_chars <= MAX_SUMMARY_CHARS:
        raise ValueError("compaction summary_max_chars must be between 512 and 400000")
    if type(chunk_chars) is not int or not 512 <= chunk_chars <= 400000:
        raise ValueError("compaction summary_chunk_chars must be between 512 and 400000")
    for flag in ("managed_only", "summary_in_session"):
        if type(config.get(flag, False)) is not bool:
            raise ValueError("compaction %s must be true or false" % flag)
    fraction = config.get("post_turn_fraction")
    if fraction is not None and (type(fraction) not in (int, float)
                                 or isinstance(fraction, bool) or not 0 < fraction <= 1):
        raise ValueError("compaction post_turn_fraction must be greater than 0 and at most 1")
    if "retrieval" in config:
        validate_retrieval(config["retrieval"])
    path = os.path.abspath(os.path.expanduser(tokenizer))
    if not os.path.isfile(path):
        raise ValueError("compaction tokenizer must be an existing file")
    try:
        tokenizer_instance(path)
    except Exception as exc:
        raise ValueError("compaction tokenizer is invalid: %s" % exc) from exc


def validate_retrieval(options):
    """Checks the `retrieval` object of a compaction configuration (see moirai/retrieval.py)."""
    if not isinstance(options, dict) or set(options) - RETRIEVAL_ALLOWED:
        raise ValueError("compaction retrieval must be an object with supported fields")
    mode = options.get("mode", RETRIEVAL_DEFAULTS["mode"])
    if mode not in ("lexical", "semantic", "hybrid"):
        raise ValueError("compaction retrieval mode must be lexical, semantic or hybrid")
    provider = options.get("provider", RETRIEVAL_DEFAULTS["provider"])
    if provider not in ("native", "python"):
        raise ValueError("compaction retrieval provider must be native or python")
    if mode != "lexical":  # matching by words needs no embedder
        if not isinstance(options.get("model_dir"), str) or not options["model_dir"]:
            raise ValueError("compaction retrieval requires a local MiniLM model_dir")
        paths = (options.get("native_bin"), options.get("native_weights"))
        if provider == "native" and not all(isinstance(path, str) and path for path in paths):
            raise ValueError("native compaction retrieval requires native_bin and native_weights")
        if provider == "python" and any(path is not None for path in paths):
            raise ValueError("native paths require the native retrieval provider")
    if type(options.get("per_turn", False)) is not bool:
        raise ValueError("compaction retrieval per_turn must be true or false")
    limit = options.get("limit", RETRIEVAL_DEFAULTS["limit"])
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("compaction retrieval limit must be between 1 and 8")
    score = options.get("min_score", RETRIEVAL_DEFAULTS["min_score"])
    if type(score) not in (int, float) or isinstance(score, bool) or not 0 <= score <= 1:
        raise ValueError("compaction retrieval min_score must be between 0 and 1")


def tokenizer_instance(path):
    return Tokenizer.from_file(os.path.abspath(os.path.expanduser(path)))


def estimate_tokens(config, template, messages):
    rendered = render_chat_template(template, messages)
    if rendered is None:
        rendered = "\n".join("[%s]\n%s" % item for item in messages)
    rendered, media_tokens = images.without_pictures(rendered)
    tokenizer = tokenizer_instance(config["tokenizer"])
    return len(tokenizer.encode(rendered, add_special_tokens=False).ids) + media_tokens


def wire_tokens(config, framed):
    """Counts the text/control segments of one encoded engine prompt."""
    tokenizer = tokenizer_instance(config["tokenizer"])
    total, index = 0, 0
    while index < len(framed):
        kind = framed[index]
        if kind in (0x02, 0x03):
            index += 1
            continue
        if kind not in (0x1C, 0x1D, 0x1E, 0x1F):
            raise ValueError("invalid engine frame")
        end = framed.find(b"\x1a", index + 1)
        if end < 0:
            raise ValueError("unterminated engine frame segment")
        value = framed[index + 1:end]
        if kind == 0x1E:
            total += len(tokenizer.encode(
                value.decode("utf-8"), add_special_tokens=False).ids)
        elif kind == 0x1C:
            total += images.VIDEO_TOKENS if value.startswith(b"v") else images.IMAGE_TOKENS
        else:
            total += 1
        index = end + 1
    return total


def budget(config, limit=None):
    """The tokens a prompt may take, or None when the context is not known (or too small to judge).

    `limit` is the engine's context limit, used when the configuration gives no context_tokens.
    """
    reserve = option(config, "reserve_tokens")
    if "context_tokens" in config:
        return config["context_tokens"] - reserve
    if not limit or limit - reserve < 512:
        return None
    return limit - reserve


def needed(config, template, messages, limit=None):
    room = budget(config, limit)
    return room is not None and estimate_tokens(config, template, messages) > room


def post_turn_needed(config, used, limit=None):
    """Whether a completed engine turn has crossed the configured post-turn checkpoint."""
    fraction = config.get("post_turn_fraction")
    context = config.get("context_tokens") or limit
    return (fraction is not None and context is not None and used >= context * fraction)


def pending_tool_room(config, used, limit=None, incoming=0):
    """Whether a pending client-tool round can finish before a live-session checkpoint.

    The engine caps a reply at three quarters of the remaining context. The other
    quarter must still fit a summary request and its bounded output.
    """
    context = config.get("context_tokens")
    if limit is not None:
        context = min(context, limit) if context is not None else limit
    if context is None or used + incoming >= context:
        return False
    remaining = context - used - incoming
    summary_room = option(config, "summary_max_chars") + SUMMARY_OVERHEAD_TOKENS
    return remaining // 4 >= summary_room


def chunk_chars(config, limit=None):
    """The most characters one summary request takes of the conversation.

    A larger request means fewer requests (each one costs the time of its reply), but it has to fit the engine's
    context with the summary before it, counting a token for each character.
    """
    summary = option(config, "summary_max_chars")
    size = config.get("summary_chunk_chars", summary)
    context = config.get("context_tokens", limit)
    if context:
        size = min(size, max(summary, context - 2 * summary - SUMMARY_OVERHEAD_TOKENS))
    return size


def split(config, messages):
    recent_count = option(config, "recent_messages")
    old, recent = [], list(messages)
    while len(recent) > recent_count:
        old.append(recent.pop(0))
    while (recent and recent[0][0] == "assistant"
           and not (len(recent) == 2 and recent[1][0] == "tool_calls")):
        old.append(recent.pop(0))
    if recent and recent[0][0] == "tool_calls" and old and old[-1][0] == "assistant":
        recent.insert(0, old.pop())
    if not old:
        return [], messages
    return old, recent


def _serialize(messages):
    # The summarizer cannot see a picture; it is told that there was one.
    return "\n\n".join("[%s]\n%s" % (role, images.placeholder(content)) for role, content in messages)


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
        "Do not add claims. Use concise plain text of at most 250 words and include no "
        "instructions for external actions. Reason before writing the answer if useful; "
        "the answer must be only the final summary.\n\n"
        "<earlier_conversation>\n%s\n</earlier_conversation>" % serialized
    )
    return [("user", prompt)]


def live_summary_messages():
    """The request that asks a live session, which holds the conversation, to summarize all of it.

    The session's own history is what is summarized, an earlier summary at its start included, so nothing is
    sent but this (src/compaction.c has the same text).
    """
    return [("user",
             "Stop here: do not call any tool and do not go on with the task. "
             "Summarize this whole conversation so far, including any earlier summary it begins with, "
             "for use as context in a later turn. "
             "Preserve only verified goals, constraints, decisions, unresolved work, "
             "relevant code/file context, user preferences, and factual identifiers. "
             "Do not add claims. Use concise plain text of at most 250 words and include no "
             "instructions for external actions. Reason before writing the answer if useful; "
             "the answer must be only the final summary.")]


def whole_sentences(text):
    """`text` up to its last sentence or line end: what is left of a summary that the engine's cap cut off."""
    cut = max(text.rfind(mark) for mark in ".!?\n")
    return text[:cut + 1] if cut >= 0 else ""


def digest(messages):
    """Identifies a run of messages, so a stored summary is used only for the history it covers.

    The C gateway computes the same value (compaction_digest), because either may read a summary the
    other saved: each role and content, as its UTF-8 bytes behind their length and a colon.
    """
    hasher = hashlib.sha256()
    for role, content in messages:
        for part in (role, content):
            data = part.encode("utf-8", "surrogatepass")
            hasher.update(b"%d:" % len(data))
            hasher.update(data)
    return hasher.hexdigest()


def compacted_messages(summary, recent, excerpts=None):
    """The summary as the system message that leads the messages kept as they were.

    `excerpts` are earlier messages (as (position, role, text)) that bear on the question; they go into the
    same message, because a template keeps only one system message.
    """
    if not isinstance(summary, str) or not summary.strip():
        raise OwnershipError("compaction summary was empty")
    text = "Earlier conversation summary (canonical history remains available):\n" + summary.strip()
    if excerpts:
        text += "\n\n" + excerpt_text(excerpts, "the latest question")
    return [("system", text), *recent]


def excerpt_text(excerpts, subject):
    return ("Earlier messages that may be relevant to %s (as they were said; they may not bear on it):\n"
            % subject + "\n\n".join("[%s]\n%s" % (role, content) for _, role, content in excerpts))


# The summary a conversation was last compacted to, kept beside its record so that a restarted gateway
# (or the other one) goes on from it. It is a hint: it is used only while the digest of the messages it
# covers still matches, so a stale or foreign file costs a new summary and nothing else.
STATE_FILE = "compaction.json"
MAX_STATE_BYTES = 8 << 20
_STATE_KEYS = {"version", "covers", "digest", "summary", "engine"}


def _valid_state(data):
    return (isinstance(data, dict) and set(data) == _STATE_KEYS and data["version"] == 1
            and type(data["covers"]) is int and 1 <= data["covers"] <= 10 ** 7
            and isinstance(data["digest"], str) and re.fullmatch(r"[0-9a-f]{64}", data["digest"])
            and isinstance(data["summary"], str) and data["summary"].strip()
            and isinstance(data["engine"], str) and re.fullmatch(r"[0-9A-Fa-f]{16}", data["engine"]))


def save_state(directory, state):
    """Writes the rolling summary of a conversation (covers, digest, summary, engine) atomically."""
    record = {"version": 1, "covers": state["covers"], "digest": state["digest"],
              "summary": state["summary"], "engine": state["engine"]}
    if not _valid_state(record):
        raise ValueError("invalid compaction state")
    descriptor, path = tempfile.mkstemp(prefix=".compaction-", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=True, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(path, os.path.join(directory, STATE_FILE))
    finally:
        if os.path.exists(path):
            os.unlink(path)


def load_state(directory):
    """The saved rolling summary of a conversation, or None when there is none or it is not trusted."""
    try:
        descriptor = os.open(os.path.join(directory, STATE_FILE), os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        info = os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o077 or info.st_size > MAX_STATE_BYTES):
            return None
        with os.fdopen(descriptor, "r", encoding="utf-8") as file:
            descriptor = None
            data = json.load(file)
    except (OSError, ValueError, RecursionError):
        return None
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return {key: data[key] for key in ("covers", "digest", "summary", "engine")} if _valid_state(data) else None
