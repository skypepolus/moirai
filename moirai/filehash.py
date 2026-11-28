"""File hashes remembered against the files' stat keys, as src/history.c does for the C gateway.

Hashing the embedding model's weights takes tens of milliseconds and a search used to do it several times.
A result is reused while every file it covers keeps its stat key (device, inode, size, mtime, ctime), and
recomputed when the key changes, like git's index. ctime cannot be set from user space, so resetting mtime
does not hide a change. A file modified within RACY_SECONDS of being hashed is never trusted from the
cache, because a later write could share its timestamps.
"""
from __future__ import annotations

import hashlib
import os
import stat
import threading
import time
from collections import OrderedDict

from .ownership import OwnershipError

RACY_SECONDS = 2.0
SLOTS = 512
BLOCK = 1024 * 1024

_lock = threading.Lock()
_cache = OrderedDict()
_hashed = 0


def hashed_bytes():
    """Bytes read to hash files since the process started (for tests)."""
    return _hashed


def clear():
    with _lock:
        _cache.clear()


def _key(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _stat(path):
    try:
        info = os.stat(path)
    except OSError as exc:
        raise OwnershipError("cannot read %s" % path) from exc
    if not stat.S_ISREG(info.st_mode):
        raise OwnershipError("cannot read %s" % path)
    return info


def update_from(digest, path):
    """Feeds the bytes of `path` into `digest`, counting them."""
    global _hashed
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(BLOCK), b""):
            digest.update(block)
            _hashed += len(block)


def remembered(tag, paths, compute):
    """compute(), reused while none of `paths` has changed since it last ran; `tag` tells computations apart."""
    paths = tuple(paths)
    infos = [_stat(path) for path in paths]
    keys = tuple(_key(info) for info in infos)
    name = (tag, paths)
    with _lock:
        found = _cache.get(name)
        if found is not None and found[0] == keys:
            _cache.move_to_end(name)
            return found[1]
    value = compute()
    if tuple(_key(_stat(path)) for path in paths) != keys:
        raise OwnershipError("%s changed while it was being hashed" % paths[0])
    newest = max(max(info.st_mtime_ns, info.st_ctime_ns) for info in infos)
    if time.time_ns() - newest >= RACY_SECONDS * 1e9:
        with _lock:
            _cache[name] = (keys, value)
            _cache.move_to_end(name)
            while len(_cache) > SLOTS:
                _cache.popitem(last=False)
    return value


def sha256_file(path):
    """The SHA-256 of a file, in hex."""
    def compute():
        digest = hashlib.sha256()
        update_from(digest, path)
        return digest.hexdigest()
    return remembered("sha256", [path], compute)


def weights_digests(path):
    """(first 64 bytes, first 16 bytes of the SHA-256 of the rest, SHA-256 of all) of an AOT weights file."""
    def compute():
        global _hashed
        whole, rest = hashlib.sha256(), hashlib.sha256()
        with open(path, "rb") as source:
            header = source.read(64)
            whole.update(header)
            for block in iter(lambda: source.read(BLOCK), b""):
                whole.update(block)
                rest.update(block)
                _hashed += len(block)
        return header, rest.digest()[:16], whole.hexdigest()
    return remembered("weights", [path], compute)
