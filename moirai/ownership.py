"""Exclusive ownership and conservative restart records for Moirae sessions."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile

INVALID_RECORD = "invalid session ownership record"


class OwnershipError(RuntimeError):
    pass


def _private_directory(path, create):
    if create:
        os.makedirs(path, mode=0o700, exist_ok=True)
    info = os.lstat(path)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise OwnershipError("session ownership directory must be private and user-owned: " + path)


def maintenance_lock(root, exclusive=False):
    root = os.path.abspath(os.path.expanduser(root))
    _private_directory(root, True)
    fd = os.open(os.path.join(root, ".maintenance.lock"),
                 os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise OwnershipError("maintenance lock must be a private user-owned file")
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise OwnershipError("session maintenance or active sessions hold the root lock") from exc
        return fd
    except BaseException:
        os.close(fd)
        raise


def _identity(model, cfg, session_root):
    config = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {"model": model, "config_hash": hashlib.sha256(config.encode()).hexdigest(),
            "engine_root": os.path.realpath(os.path.expanduser(session_root))}


class SessionOwnership:
    def __init__(self, root, session_id, model, cfg, session_root, new,
                 conversation_id=None, allow_unclean=False):
        if not re.fullmatch(r"[0-9A-Fa-f]{16}", session_id):
            raise OwnershipError("session ID must contain 16 hexadecimal digits")
        root = os.path.abspath(os.path.expanduser(root))
        _private_directory(root, True)
        self.maintenance_fd = maintenance_lock(root)
        try:
            self.directory = os.path.join(root, session_id.upper())
            if not new and not os.path.isdir(self.directory):
                raise OwnershipError("session has no ownership record; legacy sessions cannot be resumed")
            _private_directory(self.directory, new)
            self.record_path = os.path.join(self.directory, "session.json")
            self.fd = os.open(os.path.join(self.directory, "owner.lock"),
                              os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except BaseException:
            os.close(self.maintenance_fd)
            raise
        try:
            info = os.fstat(self.fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) & 0o077):
                raise OwnershipError("session lock must be a private user-owned file")
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OwnershipError("session is owned by another process") from exc
            identity = _identity(model, cfg, session_root)
            if new and os.path.lexists(self.record_path):
                raise OwnershipError("ownership record already exists for new session")
            if new:
                self.record = dict(identity, version=1, session_id=session_id.upper(),
                                   conversation_id=(conversation_id or session_id).upper(),
                                   status="active", turns=0)
            else:
                self.record = self._load()
                self._validate(session_id, identity, allow_unclean)
                self._validate_conversation_id(session_id, conversation_id)
        except BaseException:
            os.close(self.fd)
            os.close(self.maintenance_fd)
            raise

    def _validate_conversation_id(self, session_id, conversation_id):
        if self.record.get("conversation_id", session_id.upper()) != (
                conversation_id or session_id).upper():
            raise OwnershipError("engine session belongs to another conversation; use its conversation ID")

    def _validate(self, session_id, identity, allow_unclean=False):
        if any(self.record.get(key) != value for key, value in identity.items()):
            raise OwnershipError("session model or configuration does not match")
        if (self.record.get("version") != 1
                or self.record.get("session_id") != session_id.upper()
                or type(self.record.get("turns")) is not int
                or self.record["turns"] < 0):
            raise OwnershipError(INVALID_RECORD)
        if self.record.get("status") not in ("active", "clean"):
            raise OwnershipError(INVALID_RECORD)
        if not allow_unclean and self.record.get("status") != "clean":
            raise OwnershipError("session is unclean; inspect and recover it before resuming")

    def _load(self):
        try:
            fd = os.open(self.record_path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "r", encoding="utf-8") as f:
                info = os.fstat(f.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) & 0o077):
                    raise OwnershipError("session record must be a private user-owned file")
                record = json.load(f)
        except FileNotFoundError as exc:
            raise OwnershipError("session has no ownership record; legacy sessions cannot be resumed") from exc
        except ValueError as exc:
            raise OwnershipError(INVALID_RECORD) from exc
        if not isinstance(record, dict):
            raise OwnershipError(INVALID_RECORD)
        return record

    def save(self, status, turns):
        record = dict(self.record, status=status, turns=turns)
        fd, path = tempfile.mkstemp(prefix=".session-", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(record, f, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(path, self.record_path)
            directory_fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            self.record = record
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def close(self):
        try:
            os.close(self.fd)
        finally:
            os.close(self.maintenance_fd)
