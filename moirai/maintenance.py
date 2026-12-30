"""Inspect, fork, stop, and explicitly collect local sessions."""
from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
import errno
import fcntl
import json
import os
import re
import secrets
import shutil
import socket
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile

from . import history, history_vectors, paths
from .conversation import Conversation
from .coordinator import _expand
from .ownership import OwnershipError, SessionOwnership, _identity, _private_directory, maintenance_lock

ID = re.compile(r"^[0-9A-Fa-f]{16}$")
OWNER_LOCK = "owner.lock"
BACKEND_LOCK = "backend.lock"
META_SIZE = 296
META = struct.Struct("<8sIIQQQQIIQI128sI64s32s")
MAMBA_HEADER = struct.Struct("<8sIIIIQQQ32s")
RWKV2_HEADER = struct.Struct("<8sIIQIIIIII64sQQQQ")
RWKV3_HEADER = struct.Struct("<8sIIQIIIIII64sQQQQQ")
GRANITE_TURN_HEADER = struct.Struct("<8sIIQQQIIQQ")
IMAGE_PATCH = re.compile(r"^[0-9]+\.patches$")


class _StateUnavailable(RuntimeError):
    pass


class LockBusy(OwnershipError):
    pass


def _id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise OwnershipError("session ID must contain 16 hexadecimal digits")
    return value.upper()


def _root(path):
    path = os.path.abspath(os.path.expanduser(path))
    _private_directory(path, False)
    return os.path.realpath(path)


def _directory(root, session_id):
    path = os.path.join(root, _id(session_id))
    _private_directory(path, False)
    return path


def _private_file(fd, description):
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise OwnershipError(description + " must be a private user-owned file")


def _exists(path):
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False


@contextlib.contextmanager
def _file_lock(path, create=False):
    flags = os.O_RDWR | os.O_NOFOLLOW
    if create:
        flags |= os.O_CREAT
    fd = os.open(path, flags, 0o600)
    try:
        _private_file(fd, path)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LockBusy("lock is held: " + path) from exc
        yield fd
    finally:
        os.close(fd)


def _lock_state(path):
    try:
        with _file_lock(path):
            return "free"
    except FileNotFoundError:
        return "missing"
    except LockBusy:
        return "held"


def _read_record(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as source:
        _private_file(source.fileno(), path)
        try:
            result = json.load(source)
        except ValueError as exc:
            raise OwnershipError("invalid session record: " + path) from exc
    if not isinstance(result, dict):
        raise OwnershipError("invalid session record: " + path)
    return result


def _processes(session_id):
    output = subprocess.run(["ps", "-ww", "-axo", "pid=,command="], check=True,
                            capture_output=True, text=True).stdout
    pattern = re.compile(r"(?:^|\s)--session-id(?:=|\s+)" + session_id + r"(?:\s|$)",
                         re.IGNORECASE)
    result = []
    for line in output.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and pattern.search(parts[1]):
            result.append({"pid": int(parts[0]), "command": parts[1]})
    return result


def _socket_state(path):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return "missing"
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        return "unknown"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(path)
        except OSError as exc:
            if exc.errno in (errno.ECONNREFUSED, errno.ENOENT):
                return "stale"
            raise
    return "listening"


def _engine_state(engine_root, session_id):
    directory = _directory(_root(engine_root), session_id)
    return {
        "id": session_id,
        "engine_root": os.path.realpath(engine_root),
        "backend_lock": _lock_state(os.path.join(directory, BACKEND_LOCK)),
        "sockets": {name: _socket_state(os.path.join(directory, name))
                    for name in ("backend.sock", "output.sock")},
        "processes": _processes(session_id),
    }


def _assert_stopped(state):
    if (state["backend_lock"] == "held" or state["processes"]
            or any(value in ("listening", "unknown") for value in state["sockets"].values())):
        raise OwnershipError("engine may still be active or its state is unknown: " + state["id"])


def _link_identity(link):
    identity = link.get("identity")
    if (not isinstance(identity, dict)
            or not all(isinstance(identity.get(key), str) and identity[key]
                       for key in ("model", "config_hash", "engine_root"))
            or not re.fullmatch(r"[0-9a-f]{64}", identity["config_hash"])
            or not os.path.isabs(identity["engine_root"])):
        raise OwnershipError("invalid engine link identity")
    return identity


def inspect(ownership_root, conversation_id, show_pending=False):
    root = _root(ownership_root)
    conversation_id = _id(conversation_id)
    directory = _directory(root, conversation_id)
    data = Conversation.read(os.path.join(directory, "conversation.json"), conversation_id)
    result = {"id": conversation_id, "status": data["status"], "pending": data["pending"],
              "complete": data["complete"], "replayable": data["replayable"],
              "title": data["title"], "message_count": len(data["messages"]),
              "conversation_lock": _lock_state(os.path.join(directory, "conversation.lock")),
              "engines": []}
    if show_pending:
        result["pending_user"] = data["pending_user"]
    for link in data["links"]:
        identity = _link_identity(link)
        engine_dir = os.path.join(identity["engine_root"], link["id"])
        if os.path.lexists(engine_dir):
            state = _engine_state(identity["engine_root"], link["id"])
            state["directory"] = "present"
        else:
            state = {"id": link["id"], "engine_root": identity["engine_root"],
                     "directory": "missing", "processes": _processes(link["id"])}
        owner_dir = os.path.join(root, link["id"])
        if os.path.lexists(owner_dir):
            _private_directory(owner_dir, False)
            owner_lock = _lock_state(os.path.join(owner_dir, OWNER_LOCK))
            owner_path = os.path.join(owner_dir, "session.json")
            owner = _read_record(owner_path) if os.path.lexists(owner_path) else None
        else:
            owner_lock, owner = "missing", None
        state.update(model=identity["model"], revision=link["revision"],
                     owner_lock=owner_lock, owner=owner)
        result["engines"].append(state)
    return result


def _validate_forkable(data):
    if not data["complete"] or not data["replayable"]:
        raise OwnershipError("conversation does not have a complete replayable transcript")


def _validate_replay_fork(data):
    if any(message.get("controls") or message.get("tool_events")
           or any(segment.get("type") == "control"
                  for segment in message.get("segments", []))
           for message in data["messages"]):
        raise OwnershipError(
            "conversation contains model-specific control tokens or tool events")


def _locked_source_engines(stack, root, conversation_id, data):
    locked = {}
    for link in data["links"]:
        identity = _link_identity(link)
        directory = _directory(root, link["id"])
        stack.enter_context(_file_lock(os.path.join(directory, OWNER_LOCK)))
        record = _read_record(os.path.join(directory, "session.json"))
        if (record.get("version") != 1 or record.get("session_id") != link["id"]
                or record.get("conversation_id", link["id"]) != conversation_id
                or any(record.get(key) != value for key, value in identity.items())):
            raise OwnershipError("engine ownership does not match conversation link: " + link["id"])
        state = _engine_state(identity["engine_root"], link["id"])
        _assert_stopped(state)
        engine_dir = _directory(_root(identity["engine_root"]), link["id"])
        stack.enter_context(_file_lock(os.path.join(engine_dir, "context.meta")))
        stack.enter_context(_file_lock(os.path.join(engine_dir, BACKEND_LOCK)))
        state = _engine_state(identity["engine_root"], link["id"])
        if state["processes"] or any(value in ("listening", "unknown")
                                     for value in state["sockets"].values()):
            raise OwnershipError("engine may still be active or its state is unknown: " + link["id"])
        locked[link["id"]] = {"link": link, "identity": identity,
                              "record": record, "directory": engine_dir}
    return locked


def _command_name(command):
    if isinstance(command, str):
        command = [command]
    if not isinstance(command, list) or not command or not isinstance(command[0], str):
        return ""
    return os.path.basename(command[0])


def _state_kind(model_config):
    from .chat_templates import CATALOG

    template = model_config.get("chat_template")
    style = CATALOG.get(template, {}).get("style")
    if (isinstance(template, str) and
            template.startswith("granite-4.2-") and "512k" in template):
        return "granite"
    if style == "qwen3_5":
        return "qwen"
    if style == "muse":
        return "muse"
    if style == "rwkv":
        return "rwkv"
    backend = _command_name(model_config.get("backend"))
    if backend == "qwen3_5_backend":
        return "qwen"
    if backend == "muse_glimmer_backend":
        return "muse"
    if backend == "rwkv7_backend":
        return "rwkv"
    raise _StateUnavailable("the linked engine has no supported durable state format")


def _open_engine_file(path):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise _StateUnavailable("%s: %s" % (path, exc.strerror)) from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise _StateUnavailable(path + " is not a regular user-owned file")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _read_at(path, size):
    descriptor = _open_engine_file(path)
    try:
        data = os.pread(descriptor, size, 0)
        if len(data) != size:
            raise _StateUnavailable(path + " is truncated")
        return data, os.fstat(descriptor)
    finally:
        os.close(descriptor)


def _cstring(value, field):
    if b"\0" not in value:
        raise _StateUnavailable(field + " is not terminated")
    return value.split(b"\0", 1)[0]


def _session_metadata(path, source_id):
    raw, info = _read_at(path, META_SIZE)
    if info.st_size != META_SIZE:
        raise _StateUnavailable("context.meta has an invalid size")
    try:
        values = META.unpack(raw)
    except struct.error as exc:
        raise _StateUnavailable("context.meta cannot be decoded") from exc
    magic, version, struct_size, session_id = values[:4]
    if magic != b"MOIRAE01" or version != 4 or struct_size != META_SIZE:
        raise _StateUnavailable("context.meta has an unsupported format")
    if session_id != int(source_id, 16):
        raise _StateUnavailable("context.meta belongs to a different engine session")
    start, end, capacity, context_limit, status, owner, backend_pid = values[4:11]
    if (start > end or end > capacity or capacity == 0
            or start > (1 << 64) - 1 - context_limit):
        raise _StateUnavailable("context.meta has invalid history offsets")
    if status != 0 or owner != 0 or backend_pid != 0 or _cstring(values[11], "backend_kv_path"):
        raise _StateUnavailable("the engine session is not quiescent and clean")
    model = _cstring(values[13], "model")
    precision = _cstring(values[14], "precision")
    if not model or not precision:
        raise _StateUnavailable("context.meta has no model or precision")
    return {
        "raw": raw,
        "start": start,
        "end": end,
        "capacity": capacity,
        "context_limit": context_limit,
        "history_epoch": values[12],
        "model": model,
        "precision": precision,
    }


def _history_file(path, metadata):
    descriptor = _open_engine_file(path)
    try:
        info = os.fstat(descriptor)
        expected = metadata["capacity"] * 4
        if info.st_size < expected:
            raise _StateUnavailable("history.tokens is shorter than its declared capacity")
    finally:
        os.close(descriptor)


def _mamba_checkpoint(path, metadata, kind):
    raw, info = _read_at(path, MAMBA_HEADER.size)
    magic, version, header_size, epoch, flags, covers_end, ssm_bytes, conv_bytes, _ = (
        MAMBA_HEADER.unpack(raw))
    if (magic != b"MAMBAST1" or version != 1 or header_size != MAMBA_HEADER.size
            or not flags & 1):
        raise _StateUnavailable("mamba.state is not a persistent K/V checkpoint")
    if info.st_size != MAMBA_HEADER.size + ssm_bytes + conv_bytes:
        raise _StateUnavailable("mamba.state has an invalid payload size")
    if (covers_end <= metadata["start"] or covers_end > metadata["end"]
            or covers_end - metadata["start"] >= metadata["context_limit"]):
        raise _StateUnavailable("mamba.state does not cover the current history prefix")
    if ((kind == "qwen" and (epoch != 0 or metadata["history_epoch"] != 0))
            or (kind == "muse" and epoch != metadata["history_epoch"])):
        raise _StateUnavailable("mamba.state belongs to a different history epoch")


def _rwkv_checkpoint(path, metadata):
    prefix, _ = _read_at(path, 16)
    magic, version, header_size = struct.unpack("<8sII", prefix)
    if magic == b"RWKVST03" and version == 3 and header_size == RWKV3_HEADER.size:
        raw, info = _read_at(path, RWKV3_HEADER.size)
        values = RWKV3_HEADER.unpack(raw)
        history_base = values[-1]
    elif magic == b"RWKVST02" and version == 2 and header_size == RWKV2_HEADER.size:
        raw, info = _read_at(path, RWKV2_HEADER.size)
        values = RWKV2_HEADER.unpack(raw)
        history_base = 0
    else:
        raise _StateUnavailable("rwkv.state has an unsupported format")
    seen_tokens = values[3]
    history_epoch = values[9]
    channel_bytes, time_bytes, wkv_bytes, first_value_bytes = values[11:15]
    if info.st_size != header_size + channel_bytes + time_bytes + wkv_bytes + first_value_bytes:
        raise _StateUnavailable("rwkv.state has an invalid payload size")
    if history_epoch != metadata["history_epoch"] or seen_tokens < history_base:
        raise _StateUnavailable("rwkv.state belongs to a different history epoch")
    processed = seen_tokens - history_base
    expected = metadata["end"] - metadata["start"]
    if processed != expected:
        raise _StateUnavailable("rwkv.state does not cover the complete current history")


def _granite_checkpoint(path, metadata):
    raw, info = _read_at(path, GRANITE_TURN_HEADER.size)
    (magic, version, header_size, start, end, _rng, epoch, flags,
     payload_bytes, kv_bytes) = GRANITE_TURN_HEADER.unpack(raw)
    if (magic != b"GRNTUR02" or version != 2
            or header_size != GRANITE_TURN_HEADER.size or flags != 1):
        raise _StateUnavailable(
            "attention.kv is not a completed Granite turn checkpoint")
    if (start != metadata["start"] or end != metadata["end"]
            or epoch != metadata["history_epoch"]):
        raise _StateUnavailable(
            "the Granite turn checkpoint does not cover the current history")
    if (not payload_bytes or not kv_bytes
            or info.st_size != GRANITE_TURN_HEADER.size + payload_bytes + 32):
        raise _StateUnavailable(
            "the Granite turn checkpoint has an invalid payload size")


def _image_patches(directory):
    if not os.path.lexists(directory):
        return []
    _private_directory(directory, False)
    result = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if not IMAGE_PATCH.fullmatch(entry.name):
                continue
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                raise _StateUnavailable("an image patch is not a regular file")
            result.append(entry.name)
    return sorted(result)


def _state_plan(candidate, models, data):
    if data["status"] != "clean" or data["pending"]:
        raise _StateUnavailable("state cloning requires a clean conversation without a pending turn")
    if candidate["record"].get("status") != "clean":
        raise _StateUnavailable("the linked engine ownership record is not clean")
    turns = candidate["record"].get("turns")
    if type(turns) is not int or turns < 0:
        raise _StateUnavailable("the linked engine ownership record has an invalid turn count")
    model = candidate["identity"]["model"]
    model_config = models.get(model) if models is not None else None
    if model_config is None:
        raise _StateUnavailable("the configured model identity is unavailable")
    if _identity(model, model_config, candidate["identity"]["engine_root"]) != candidate["identity"]:
        raise _StateUnavailable("the current model configuration does not match the linked engine")
    kind = _state_kind(model_config)
    directory = candidate["directory"]
    metadata = _session_metadata(os.path.join(directory, "context.meta"), candidate["link"]["id"])
    history = os.path.join(directory, "history.tokens")
    _history_file(history, metadata)
    files = ["history.tokens", "context.meta"]
    if kind == "rwkv":
        _rwkv_checkpoint(os.path.join(directory, "rwkv.state"), metadata)
        files.append("rwkv.state")
    elif kind == "granite":
        _granite_checkpoint(os.path.join(directory, "attention.kv"), metadata)
        files.append("attention.kv")
    else:
        descriptor = _open_engine_file(os.path.join(directory, "attention.kv"))
        os.close(descriptor)
        _mamba_checkpoint(os.path.join(directory, "mamba.state"), metadata, kind)
        files.extend(("mamba.state", "attention.kv"))
    patches = _image_patches(os.path.join(directory, "images")) if kind in ("qwen", "muse") else []
    return {
        "kind": kind,
        "model": model,
        "model_config": model_config,
        "source": candidate,
        "metadata": metadata,
        "files": files,
        "patches": patches,
        "turns": turns,
    }


def _state_fork_plan(source, locked, models):
    if not locked:
        raise _StateUnavailable("the conversation has no linked engine session")
    revision = len(source.data["messages"])
    digest = source._digest()
    for link in reversed(source.data["links"]):
        if (link.get("revision") == revision and link.get("digest") == digest):
            candidate = locked[link["id"]]
            try:
                return _state_plan(candidate, models, source.data)
            except _StateUnavailable:
                raise
            except (OSError, OwnershipError, ValueError, struct.error) as exc:
                raise _StateUnavailable("the linked engine state is unavailable: %s" % exc) from exc
    raise _StateUnavailable("no linked engine exactly represents the completed conversation")


def _clone_file(source, target_directory, name):
    source_fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    target_fd = os.open(target_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(source_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise _StateUnavailable(source + " is not a regular user-owned file")
        try:
            clone = ctypes.CDLL(None, use_errno=True).fclonefileat
        except AttributeError as exc:
            raise _StateUnavailable("clonefile() is unavailable") from exc
        clone.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32)
        clone.restype = ctypes.c_int
        if clone(source_fd, target_fd, os.fsencode(name), 0) != 0:
            error = ctypes.get_errno()
            if error in {errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
                         errno.EXDEV, errno.ENOSPC}:
                raise _StateUnavailable("clonefile() is unavailable: " + os.strerror(error))
            raise OSError(error, os.strerror(error), source)
        destination_fd = os.open(os.path.join(target_directory, name),
                                 os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(destination_fd)
        finally:
            os.close(destination_fd)
        os.fsync(target_fd)
    finally:
        os.close(target_fd)
        os.close(source_fd)


def _remove_sqlite_file(path):
    for suffix in ("", "-journal", "-wal", "-shm"):
        try:
            os.unlink(path + suffix)
        except FileNotFoundError:
            pass


def _rekey_history_index(path, name, source_id, target_id, digest, message_count):
    for suffix in ("-journal", "-wal", "-shm"):
        if os.path.lexists(path + suffix):
            raise OwnershipError("the cloned index has an active SQLite sidecar")
    connection = sqlite3.connect(path)
    try:
        journal = connection.execute("PRAGMA journal_mode=DELETE").fetchone()
        if journal is None or journal[0].lower() != "delete":
            raise OwnershipError("could not put the cloned index in delete-journal mode")
        if name == history.INDEX_NAME:
            rows = connection.execute(
                "SELECT version, conversation_id, digest FROM metadata").fetchall()
            expected_tables = ("messages",)
            if len(rows) != 1 or rows[0] != (
                    history.INDEX_VERSION, source_id, digest):
                raise OwnershipError("the full-text index is stale or incompatible")
        elif name == history_vectors.INDEX_NAME:
            rows = connection.execute(
                "SELECT version, conversation_id, digest, model FROM metadata").fetchall()
            expected_tables = ("chunks", "progress")
            if (len(rows) != 1 or rows[0][:3] != (
                    history_vectors.INDEX_VERSION, source_id, digest)
                    or not isinstance(rows[0][3], str) or not rows[0][3]):
                raise OwnershipError("the vector index is stale or incompatible")
            progress = connection.execute(
                "SELECT message_count FROM progress").fetchall()
            if len(progress) != 1 or progress[0][0] != message_count:
                raise OwnershipError("the vector index has invalid progress")
        else:
            raise OwnershipError("unknown history index")
        for table in expected_tables:
            found = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone()
            if found is None:
                raise OwnershipError("the index is missing its %s table" % table)
        with connection:
            cursor = connection.execute(
                "UPDATE metadata SET conversation_id = ? WHERE conversation_id = ?",
                (target_id, source_id))
            if cursor.rowcount != 1:
                raise OwnershipError("the index metadata did not have one source conversation")
    finally:
        connection.close()
    for suffix in ("-journal", "-wal", "-shm"):
        if os.path.lexists(path + suffix):
            raise OwnershipError("the cloned index retained an SQLite %s sidecar" % suffix[1:])
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise OwnershipError("the cloned index is not a private regular file")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _clone_history_indexes(source, target_directory, target_id):
    cloned, fallback = [], []
    digest = source._digest()
    for name in (history.INDEX_NAME, history_vectors.INDEX_NAME):
        original = os.path.join(source.directory, name)
        if not os.path.lexists(original):
            continue
        target = os.path.join(target_directory, name)
        try:
            for suffix in ("-journal", "-wal", "-shm"):
                if os.path.lexists(original + suffix):
                    raise OwnershipError("the source index has an active SQLite sidecar")
            _clone_file(original, target_directory, name)
            _rekey_history_index(
                target, name, source.id, target_id, digest,
                len(source.data["messages"]))
            cloned.append(name)
        except (OSError, OwnershipError, sqlite3.Error, _StateUnavailable) as exc:
            _remove_sqlite_file(target)
            fallback.append("%s: %s" % (name, exc))
    if cloned:
        _sync_directory(target_directory)
    return cloned, "; ".join(fallback)


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rewrite_session_id(path, session_id):
    descriptor = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    try:
        raw = os.pread(descriptor, META_SIZE, 0)
        if len(raw) != META_SIZE:
            raise OwnershipError("cloned context.meta is truncated")
        values = list(META.unpack(raw))
        values[3] = int(session_id, 16)
        values[8] = 0
        values[9] = 0
        values[10] = 0
        values[11] = b""
        updated = META.pack(*values)
        if os.pwrite(descriptor, updated, 0) != len(updated):
            raise OwnershipError("could not rewrite cloned context.meta")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _clone_engine_session(plan, session_id, destination=None):
    source = plan["source"]
    engine_root = source["identity"]["engine_root"]
    destination = destination or os.path.join(engine_root, session_id)
    try:
        os.mkdir(destination, 0o700)
    except FileExistsError:
        raise
    try:
        for name in plan["files"]:
            _clone_file(os.path.join(source["directory"], name), destination, name)
        if plan["patches"]:
            images = os.path.join(destination, "images")
            os.mkdir(images, 0o700)
            for name in plan["patches"]:
                _clone_file(os.path.join(source["directory"], "images", name), images, name)
        _rewrite_session_id(os.path.join(destination, "context.meta"), session_id)
        descriptor = os.open(os.path.join(destination, BACKEND_LOCK),
                             os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        _sync_directory(destination)
        _sync_directory(os.path.dirname(destination))
        return destination
    except BaseException:
        shutil.rmtree(destination)
        raise


def _reserve_fork_id(root, engine_root=None):
    for _ in range(100):
        new_id = secrets.token_hex(8).upper()
        if os.path.lexists(os.path.join(root, new_id)):
            continue
        if engine_root is not None:
            if os.path.realpath(engine_root) == os.path.realpath(root):
                raise _StateUnavailable("engine and ownership roots are the same")
            if os.path.lexists(os.path.join(engine_root, new_id)):
                continue
        owner_stage = tempfile.mkdtemp(prefix=".fork-", dir=root)
        os.chmod(owner_stage, 0o700)
        directory = os.path.join(owner_stage, new_id)
        os.mkdir(directory, 0o700)
        engine_stage = None
        engine_directory = None
        if engine_root is not None:
            try:
                engine_stage = tempfile.mkdtemp(
                    prefix=".fork-", dir=engine_root)
                os.chmod(engine_stage, 0o700)
                engine_directory = os.path.join(engine_stage, new_id)
            except BaseException:
                shutil.rmtree(owner_stage)
                raise
        _sync_directory(owner_stage)
        return (new_id, owner_stage, directory,
                engine_stage, engine_directory)
    raise OwnershipError("could not allocate a new conversation ID")


def fork(ownership_root, conversation_id, models=None, require_quiescent=True):
    root = _root(ownership_root)
    conversation_id = _id(conversation_id)
    source = Conversation(root, conversation_id, allow_unclean=True)
    try:
        _validate_forkable(source.data)
        with contextlib.ExitStack() as stack:
            state_plan = None
            state_reason = None
            if require_quiescent:
                locked = _locked_source_engines(
                    stack, root, conversation_id, source.data)
                try:
                    state_plan = _state_fork_plan(source, locked, models or {})
                except _StateUnavailable as exc:
                    state_reason = str(exc)
            else:
                try:
                    locked = _locked_source_engines(
                        stack, root, conversation_id, source.data)
                    state_plan = _state_fork_plan(
                        source, locked, models or {})
                except (OSError, OwnershipError, _StateUnavailable) as exc:
                    state_reason = str(exc)
            if state_plan is None:
                _validate_replay_fork(source.data)
            state_root = (state_plan["source"]["identity"]["engine_root"]
                          if state_plan is not None else None)
            try:
                (new_id, owner_stage, directory,
                 engine_stage, engine_directory) = _reserve_fork_id(
                    root, state_root)
            except _StateUnavailable as exc:
                state_reason = str(exc)
                state_plan = None
                (new_id, owner_stage, directory,
                 engine_stage, engine_directory) = _reserve_fork_id(root)
            try:
                if state_plan is not None:
                    try:
                        _clone_engine_session(
                            state_plan, new_id, engine_directory)
                    except _StateUnavailable as exc:
                        state_reason = str(exc)
                        state_plan = None
                if state_plan is None:
                    _validate_replay_fork(source.data)
                target = Conversation(owner_stage, new_id, create=True)
                try:
                    target.data["messages"] = copy.deepcopy(source.data["messages"])
                    target.data["title"] = source.data["title"]
                    target.data["status"] = "clean"
                    if state_plan is not None:
                        owner = SessionOwnership(
                            owner_stage, new_id, state_plan["model"],
                            state_plan["model_config"],
                            state_plan["source"]["identity"]["engine_root"],
                            new=True, conversation_id=new_id)
                        try:
                            owner.save("clean", state_plan["turns"])
                        finally:
                            owner.close()
                        link = copy.deepcopy(state_plan["source"]["link"])
                        link["id"] = new_id
                        target.data["links"] = [link]
                    target.save()
                    from . import compaction
                    saved = compaction.load_state(source.directory)
                    if saved:
                        if state_plan is not None:
                            saved = dict(saved, engine=new_id)
                        compaction.save_state(target.directory, saved)
                    history_indexes, history_index_fallback = _clone_history_indexes(
                        source, directory, new_id)
                finally:
                    target.close()
                if state_plan is not None:
                    os.rename(
                        engine_directory,
                        os.path.join(state_root, new_id))
                os.rename(
                    directory, os.path.join(root, new_id))
                if state_plan is not None:
                    _sync_directory(state_root)
                try:
                    _sync_directory(root)
                except OSError as exc:
                    print(
                        "moirai: fork %s was published, but its "
                        "directory sync failed: %s" %
                        (new_id, exc), file=sys.stderr)
            except BaseException:
                if state_plan is not None:
                    final_engine = os.path.join(state_root, new_id)
                    if os.path.lexists(final_engine):
                        shutil.rmtree(final_engine)
                shutil.rmtree(owner_stage, ignore_errors=True)
                if engine_stage is not None:
                    shutil.rmtree(engine_stage, ignore_errors=True)
                raise
            shutil.rmtree(owner_stage, ignore_errors=True)
            if engine_stage is not None:
                shutil.rmtree(engine_stage, ignore_errors=True)
        result = {"source_id": conversation_id, "conversation_id": new_id,
                  "mode": "state" if state_plan is not None else "replay",
                  "engine_id": new_id if state_plan is not None else None,
                  "history_indexes": history_indexes,
                "pending_preserved_in_source": source.data["pending"],
                "message_count": len(source.data["messages"])}
        if state_plan is not None:
            result["state_kind"] = state_plan["kind"]
        elif state_reason:
            result["state_fallback"] = state_reason
        if history_index_fallback:
            result["history_index_fallback"] = history_index_fallback
        return result
    finally:
        source.close()


def stop(ownership_root, session_root, models, conversation_id, engine_id):
    root = _root(ownership_root)
    conversation_id, engine_id = _id(conversation_id), _id(engine_id)
    conversation = Conversation(root, conversation_id, allow_unclean=True)
    try:
        link = next((item for item in conversation.data["links"] if item["id"] == engine_id), None)
        if link is None:
            raise OwnershipError("engine session is not linked to this conversation")
        identity = _link_identity(link)
        model = identity["model"]
        if model not in models or _identity(model, models[model], session_root) != identity:
            raise OwnershipError("configured model or engine root does not match the recorded session")
        command = models[model].get("shutdown")
        if not command:
            raise OwnershipError("model has no configured shutdown command")
        owner = SessionOwnership(root, engine_id, model, models[model], session_root,
                                 new=False, conversation_id=conversation_id, allow_unclean=True)
        try:
            state = _engine_state(session_root, engine_id)
            if (state["backend_lock"] != "held" and not state["processes"]
                    and not any(value == "listening" for value in state["sockets"].values())):
                raise OwnershipError("no running engine or frontend was found")
            result = subprocess.run(_expand(command) + ["--session-id", engine_id],
                                    capture_output=True, text=True, timeout=1210)
            if result.returncode:
                raise OwnershipError("shutdown failed (exit %d): %s" %
                                     (result.returncode, result.stderr.strip()))
            state = _engine_state(session_root, engine_id)
            _assert_stopped(state)
            return {"status": "stopped", "engine": state,
                    "conversation_status": conversation.data["status"],
                    "pending": conversation.data["pending"]}
        finally:
            owner.close()
    finally:
        conversation.close()


def _conversation_links(entry):
    if not entry.is_dir(follow_symlinks=False):
        raise OwnershipError("invalid ownership session directory: " + entry.path)
    _private_directory(entry.path, False)
    path = os.path.join(entry.path, "conversation.json")
    if not _exists(path):
        if _exists(os.path.join(entry.path, "conversation.lock")):
            raise OwnershipError("conversation record is missing: " + entry.path)
        return []
    return Conversation.read(path, entry.name.upper())["links"]


def _references(roots):
    references = set()
    for root in roots:
        with os.scandir(root) as entries:
            for entry in entries:
                if ID.fullmatch(entry.name):
                    for link in _conversation_links(entry):
                        identity = _link_identity(link)
                        references.add((os.path.realpath(identity["engine_root"]), link["id"]))
    return references


def gc_list(engine_root, roots):
    engine_root = _root(engine_root)
    roots = sorted({_root(root) for root in roots})
    references = _references(roots)
    candidates = []
    with os.scandir(engine_root) as entries:
        for entry in entries:
            if not ID.fullmatch(entry.name):
                continue
            if not entry.is_dir(follow_symlinks=False):
                raise OwnershipError("invalid engine session directory: " + entry.path)
            session_id = entry.name.upper()
            if (engine_root, session_id) not in references:
                candidates.append(session_id)
    return {"engine_root": engine_root, "ownership_roots": roots,
            "unreferenced_session_ids": sorted(candidates),
            "scope": "snapshot of listed roots only; other roots and direct Moirae use are unknown"}


def _assert_no_engine_artifacts(directory, session_id):
    if (_processes(session_id)
            or any(_exists(os.path.join(directory, name))
                   for name in ("backend.sock", "output.sock"))):
        raise OwnershipError("engine processes or socket files are present: " + session_id)


def gc_delete(engine_root, roots, session_id):
    if not shutil.rmtree.avoids_symlink_attacks:
        raise OwnershipError("safe directory deletion is unavailable on this platform")
    engine_root = _root(engine_root)
    roots = sorted({_root(root) for root in roots})
    session_id = _id(session_id)
    with contextlib.ExitStack() as stack:
        for root in roots:
            fd = maintenance_lock(root, exclusive=True)
            stack.callback(os.close, fd)
        references = _references(roots)
        if (engine_root, session_id) in references:
            raise OwnershipError("engine session is still referenced by a conversation")
        for root in roots:
            owner_dir = os.path.join(root, session_id)
            if _exists(owner_dir):
                _private_directory(owner_dir, False)
                lock_path = os.path.join(owner_dir, OWNER_LOCK)
                if not _exists(lock_path):
                    raise OwnershipError("owner lock is missing: " + owner_dir)
                stack.enter_context(_file_lock(lock_path))
        directory = _directory(engine_root, session_id)
        stack.enter_context(_file_lock(os.path.join(directory, "context.meta")))
        stack.enter_context(_file_lock(os.path.join(directory, BACKEND_LOCK), create=True))
        _assert_no_engine_artifacts(directory, session_id)
        _remove_directory(engine_root, directory, session_id)
    return {"status": "deleted", "session_id": session_id, "engine_root": engine_root}


def _remove_directory(engine_root, directory, session_id):
    quarantine = tempfile.mkdtemp(prefix=".moirai-gc-", dir=engine_root)
    destination = os.path.join(quarantine, session_id)
    try:
        os.rename(directory, destination)
    except OSError:
        os.rmdir(quarantine)
        raise
    try:
        shutil.rmtree(destination)
        os.rmdir(quarantine)
    except OSError as exc:
        raise OwnershipError("deletion incomplete; inspect quarantine: " + quarantine) from exc


def discard_engine_session(engine_root, session_id):
    """Removes an engine session that this process created and that no conversation links.

    It is for sessions nobody can resume: compaction summaries, sessions that failed to start and
    sessions a compaction replaced. Anything in use is left for `gc`. Returns whether it was removed.
    """
    if os.environ.get("MOIRAI_KEEP_ENGINE_SESSIONS") or not shutil.rmtree.avoids_symlink_attacks:
        return False
    try:
        engine_root = _root(engine_root)
        session_id = _id(session_id)
        directory = _directory(engine_root, session_id)
        with contextlib.ExitStack() as stack:
            if _exists(os.path.join(directory, "context.meta")):
                stack.enter_context(_file_lock(os.path.join(directory, "context.meta")))
            stack.enter_context(_file_lock(os.path.join(directory, BACKEND_LOCK), create=True))
            _assert_no_engine_artifacts(directory, session_id)
            _remove_directory(engine_root, directory, session_id)
        return True
    except (OSError, OwnershipError, subprocess.SubprocessError) as exc:
        print("moirai: kept engine session %s: %s" % (session_id, exc), file=sys.stderr)
        return False


def _confirm(action, session_id, supplied):
    expected = action + " " + session_id
    if supplied is None:
        try:
            supplied = input("Type %s to continue: " % expected)
        except EOFError as exc:
            raise OwnershipError("confirmation cancelled; no action taken") from exc
    if supplied != expected:
        raise OwnershipError("confirmation did not match; no action taken")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Moirai JSON configuration")
    parser.add_argument("--other-ownership-root", action="append", default=[],
                        help="additional ownership root to include in garbage-collection scans")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_parser = commands.add_parser("inspect")
    inspect_parser.add_argument("conversation_id")
    inspect_parser.add_argument("--show-pending", action="store_true")
    fork_parser = commands.add_parser("fork")
    fork_parser.add_argument("conversation_id")
    fork_parser.add_argument("--confirm")
    stop_parser = commands.add_parser("stop")
    stop_parser.add_argument("conversation_id")
    stop_parser.add_argument("engine_id")
    stop_parser.add_argument("--confirm")
    gc_parser = commands.add_parser("gc")
    gc_commands = gc_parser.add_subparsers(dest="gc_command", required=True)
    gc_commands.add_parser("list")
    delete_parser = gc_commands.add_parser("delete")
    delete_parser.add_argument("engine_id")
    delete_parser.add_argument("--quiescent", action="store_true",
                               help="assert all Moirai, C gateway, and direct Moirae users are stopped")
    delete_parser.add_argument("--confirm")
    args = parser.parse_args(argv)
    try:
        with open(args.config, encoding="utf-8") as source:
            config = paths.expand_config(json.load(source))
        root = config.get("ownership_root") or paths.ownership_session_root()
        engine_root = config.get("session_root") or paths.engine_session_root()
        if args.command == "inspect":
            result = inspect(root, args.conversation_id, args.show_pending)
        elif args.command == "fork":
            conversation_id = _id(args.conversation_id)
            _confirm("FORK", conversation_id, args.confirm)
            result = fork(root, conversation_id, config["models"])
        elif args.command == "stop":
            engine_id = _id(args.engine_id)
            _confirm("STOP", engine_id, args.confirm)
            result = stop(root, engine_root, config["models"], args.conversation_id, engine_id)
        elif args.gc_command == "list":
            result = gc_list(engine_root, [root] + args.other_ownership_root)
        else:
            if not args.quiescent:
                raise OwnershipError("deletion requires --quiescent: stop all users of the engine root")
            engine_id = _id(args.engine_id)
            print("Warning: other ownership roots and direct Moirae use cannot be ruled out.",
                  file=sys.stderr)
            _confirm("DELETE", engine_id, args.confirm)
            result = gc_delete(engine_root, [root] + args.other_ownership_root, engine_id)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OwnershipError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print("moirai maintenance: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
