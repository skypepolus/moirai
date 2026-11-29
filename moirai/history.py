"""Rebuild and search a private full-text index of one conversation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import tempfile

from . import paths
from .conversation import Conversation
from .ownership import OwnershipError, _private_directory


INDEX_NAME = "history.sqlite3"
INDEX_VERSION = 1
MAX_RESULTS = 50
MAX_QUERY = 4096
MAX_EXCERPT = 500


def _conversation(root, conversation_id):
    if not isinstance(conversation_id, str) or not re.fullmatch(
            r"[0-9A-Fa-f]{16}", conversation_id):
        raise OwnershipError("conversation ID must contain 16 hexadecimal digits")
    root = os.path.abspath(os.path.expanduser(root))
    _private_directory(root, False)
    conversation_id = conversation_id.upper()
    directory = os.path.join(root, conversation_id)
    _private_directory(directory, False)
    return directory, conversation_id


def _snapshot(directory, conversation_id):
    data = Conversation.read(os.path.join(directory, "conversation.json"), conversation_id)
    return data["messages"], _message_digest(data["messages"])


def _message_digest(messages):
    payload = json.dumps(messages, sort_keys=True, ensure_ascii=True,
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _private_index(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError as exc:
        raise OwnershipError("history index is missing; rebuild it first") from exc
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise OwnershipError("history index must be a private user-owned file")
    finally:
        os.close(fd)


def rebuild(root, conversation_id):
    directory, conversation_id = _conversation(root, conversation_id)
    messages, digest = _snapshot(directory, conversation_id)
    fd, temporary = tempfile.mkstemp(prefix=".history-", suffix=".sqlite3", dir=directory)
    os.close(fd)
    try:
        connection = sqlite3.connect(temporary)
        try:
            with connection:
                connection.execute("CREATE TABLE metadata (version INTEGER NOT NULL, "
                                   "conversation_id TEXT NOT NULL, digest TEXT NOT NULL)")
                connection.execute("CREATE VIRTUAL TABLE messages USING fts5("
                                   "position UNINDEXED, role UNINDEXED, content)")
                connection.execute("INSERT INTO metadata VALUES (?, ?, ?)",
                                   (INDEX_VERSION, conversation_id, digest))
                connection.executemany("INSERT INTO messages VALUES (?, ?, ?)",
                                       ((i, message["role"], message["content"])
                                        for i, message in enumerate(messages)))
        finally:
            connection.close()
        if _snapshot(directory, conversation_id)[1] != digest:
            raise OwnershipError("conversation changed during indexing; rebuild again")
        fd = os.open(temporary, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, os.path.join(directory, INDEX_NAME))
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"conversation_id": conversation_id, "indexed_messages": len(messages)}


def search(root, conversation_id, query, limit=10):
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY:
        raise OwnershipError("query must be non-empty and at most %d characters" % MAX_QUERY)
    if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
        raise OwnershipError("limit must be between 1 and %d" % MAX_RESULTS)
    directory, conversation_id = _conversation(root, conversation_id)
    index = os.path.join(directory, INDEX_NAME)
    _private_index(index)
    _, digest = _snapshot(directory, conversation_id)
    connection = sqlite3.connect(Path(index).as_uri() + "?mode=ro", uri=True)
    try:
        metadata = connection.execute(
            "SELECT version, conversation_id, digest FROM metadata").fetchall()
        if metadata != [(INDEX_VERSION, conversation_id, digest)]:
            raise OwnershipError("history index is stale or incompatible; rebuild it first")
        rows = connection.execute(
            "SELECT position, role, snippet(messages, 2, '', '', ' ... ', 32) "
            "FROM messages WHERE messages MATCH ? ORDER BY bm25(messages), position LIMIT ?",
            (query, limit)).fetchall()
    finally:
        connection.close()
    if _snapshot(directory, conversation_id)[1] != digest:
        raise OwnershipError("conversation changed during search; rebuild the index")
    return {"conversation_id": conversation_id,
            "results": [{"message_index": position, "role": role,
                         "excerpt": excerpt[:MAX_EXCERPT]}
                        for position, role, excerpt in rows]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Moirai JSON configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    rebuild_parser = commands.add_parser("rebuild")
    rebuild_parser.add_argument("conversation_id")
    search_parser = commands.add_parser("search")
    search_parser.add_argument("conversation_id")
    search_parser.add_argument("query", help="SQLite FTS5 query")
    search_parser.add_argument("--limit", type=int, default=10)
    vector_rebuild = commands.add_parser("vector-rebuild")
    vector_rebuild.add_argument("conversation_id")
    vector_rebuild.add_argument("--model-dir", required=True, help="local embedding model directory")
    vector_search = commands.add_parser("vector-search")
    vector_search.add_argument("conversation_id")
    vector_search.add_argument("query", help="semantic search query")
    vector_search.add_argument("--model-dir", required=True, help="local embedding model directory")
    vector_search.add_argument("--limit", type=int, default=10)
    for vector_parser in (vector_rebuild, vector_search):
        vector_parser.add_argument("--provider", choices=("python", "native"), default="python")
        vector_parser.add_argument("--native-bin", help="native MiniLM executable")
        vector_parser.add_argument("--native-weights", help="native MiniLM AOT weights")
    args = parser.parse_args(argv)
    try:
        with open(args.config, encoding="utf-8") as source:
            config = json.load(source)
        if not isinstance(config, dict):
            raise OwnershipError("configuration must be a JSON object")
        root = config.get("ownership_root") or paths.ownership_session_root()
        if not isinstance(root, str) or not root:
            raise OwnershipError("ownership_root must be a non-empty path")
        if args.command == "rebuild":
            result = rebuild(root, args.conversation_id)
        elif args.command == "search":
            result = search(root, args.conversation_id, args.query, args.limit)
        else:
            from . import history_vectors
            if args.command == "vector-rebuild":
                result = history_vectors.rebuild(root, args.conversation_id, args.model_dir,
                                                 args.provider, args.native_bin, args.native_weights)
            else:
                result = history_vectors.search(root, args.conversation_id, args.query,
                                                args.model_dir, args.limit, args.provider,
                                                args.native_bin, args.native_weights)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (RuntimeError, OSError, ValueError, sqlite3.Error) as exc:
        print("moirai history: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
