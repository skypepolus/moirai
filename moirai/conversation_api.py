"""Listing and reading the conversations the gateway owns, for a client that cannot read its files (HTTP).

    GET /v1/moirai/conversations[?limit=N]   the newest conversations: id, title, model, message count, modified time
    GET /v1/moirai/conversations/<ID>        one conversation's messages (role and text)

Both gateways serve the same JSON (src/conversations.c is the C one). The records are the private files of the
ownership root; one that fails the gateway's own validation is not listed.
"""
from __future__ import annotations

import os
import re

from .conversation import Conversation
from .ownership import OwnershipError

ID = re.compile(r"^[0-9A-F]{16}$")
DEFAULT_LIMIT = 50
MAX_LIMIT = 500
TITLE_CHARACTERS = 60


def clamp_limit(text):
    """The `limit` of a request (its text, or None): a whole number from 1 to MAX_LIMIT, else the default."""
    try:
        number = int(text)
    except (TypeError, ValueError):
        return DEFAULT_LIMIT
    return min(max(number, 1), MAX_LIMIT)


def _title(data):
    if isinstance(data.get("title"), str) and data["title"]:
        return data["title"]
    for message in data["messages"]:
        if message["role"] == "user":
            return " ".join(message["content"].split())[:TITLE_CHARACTERS]
    return ""


def _model(data):
    for link in reversed(data["links"]):
        model = link["identity"].get("model")
        if isinstance(model, str):
            return model
    return ""


def _read(root, session_id):
    path = os.path.join(root, session_id, "conversation.json")
    try:
        return Conversation.read(path, session_id), os.stat(path).st_mtime
    except (OwnershipError, OSError):
        return None, 0.0


def listing(root, limit, active=None):
    """The newest `limit` conversations of the ownership root `root` (`active`: the ID the gateway has open)."""
    root = os.path.expanduser(root)
    found = []
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if ID.match(entry.name) and entry.is_dir(follow_symlinks=False):
                    try:
                        found.append((os.stat(os.path.join(entry.path, "conversation.json")).st_mtime, entry.name))
                    except OSError:
                        continue    # an engine session's owner directory, or a conversation that was never saved
    except OSError:
        return []
    result = []
    for _, session_id in sorted(found, reverse=True):
        if len(result) == limit:
            break
        data, modified = _read(root, session_id)
        if data is None:
            continue
        result.append({"id": session_id, "title": _title(data), "model": _model(data),
                       "messages": len(data["messages"]), "modified": modified, "status": data["status"],
                       "active": session_id == active})
    return result


def detail(root, session_id, active=None):
    """One conversation as {"id", "title", "model", "status", "active", "messages": [{"role", "content"}]}, or None."""
    session_id = session_id.upper()
    if not ID.match(session_id):
        return None
    data, modified = _read(os.path.expanduser(root), session_id)
    if data is None:
        return None
    return {"id": session_id, "title": data["title"], "model": _model(data), "status": data["status"],
            "active": session_id == active, "modified": modified,
            "messages": [{"role": m["role"], "content": m["content"]} for m in data["messages"]]}
