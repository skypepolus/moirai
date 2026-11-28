"""Local semantic search over completed canonical conversation messages."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import tempfile

from . import filehash, history
from .ownership import OwnershipError


INDEX_NAME = "history-vectors.sqlite3"
INDEX_VERSION = 1
MAX_DIMENSIONS = 16384
BATCH_SIZE = 16


def _fingerprint(model_dir):
    root = os.path.abspath(os.path.expanduser(model_dir))
    if not os.path.isdir(root):
        raise OwnershipError("embedding model must be an existing local directory")
    files = []
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(name for name in subdirs if name != ".cache")
        if any(os.path.islink(os.path.join(directory, name)) for name in subdirs):
            raise OwnershipError("embedding model directories must not contain symlinks")
        for name in sorted(names):
            path = os.path.join(directory, name)
            if os.path.islink(path) or not os.path.isfile(path):
                raise OwnershipError("embedding model files must be regular files without symlinks")
            files.append((os.path.relpath(path, root), path))
    if not files:
        raise OwnershipError("embedding model directory is empty")
    ordered = sorted(files)

    def compute():
        digest = hashlib.sha256()
        for name, path in ordered:
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            filehash.update_from(digest, path)
            digest.update(b"\0")
        return digest.hexdigest()
    return root, filehash.remembered(("tree", root), [path for _, path in ordered], compute)


class LocalEmbedder:
    def __init__(self, model_dir):
        self.path, fingerprint = _fingerprint(model_dir)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise OwnershipError(
                "semantic search requires the optional requirements-vector.txt dependencies") from exc
        self.model = SentenceTransformer(self.path, local_files_only=True,
                                         trust_remote_code=False, device="cpu")
        if self.model.default_prompt_name is not None:
            raise OwnershipError("embedding models with a default prompt are not supported")
        self.tokenizer = self.model.tokenizer
        if not self.tokenizer.is_fast:
            raise OwnershipError("embedding model requires a fast tokenizer with text offsets")
        self.dimensions = self.model.get_sentence_embedding_dimension()
        if (type(self.dimensions) is not int or
                not 1 <= self.dimensions <= MAX_DIMENSIONS):
            raise OwnershipError("invalid embedding dimension")
        max_sequence = self.model.max_seq_length
        if type(max_sequence) is not int:
            raise OwnershipError("embedding model has no valid token limit")
        self.input_limit = max_sequence - self.tokenizer.num_special_tokens_to_add(False)
        if self.input_limit < 1:
            raise OwnershipError("embedding model has no usable token window")
        self.window = min(64, self.input_limit)
        self.overlap = min(16, self.window // 4)
        self.identity = {
            "model_sha256": fingerprint,
            "sentence_transformers": importlib.metadata.version("sentence-transformers"),
            "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"),
            "torch": importlib.metadata.version("torch"),
            "numpy": importlib.metadata.version("numpy"),
            "dimensions": self.dimensions,
            "input_limit": self.input_limit,
            "window": self.window,
            "overlap": self.overlap,
        }

    def check_model(self):
        if _fingerprint(self.path)[1] != self.identity["model_sha256"]:
            raise OwnershipError("embedding model changed; rebuild the vector index")

    def chunks(self, text):
        offsets = self.tokenizer(text, add_special_tokens=False,
                                 return_offsets_mapping=True)["offset_mapping"]
        start = 0
        while start < len(offsets):
            end = min(start + self.window, len(offsets))
            char_start = 0 if start == 0 else offsets[start][0]
            char_end = len(text) if end == len(offsets) else offsets[end - 1][1]
            while len(self.tokenizer(text[char_start:char_end],
                                     add_special_tokens=False)["input_ids"]) > self.window:
                end -= 1
                if end <= start:
                    raise OwnershipError("could not fit a text chunk into the embedding model")
                char_end = offsets[end - 1][1]
            if not 0 <= char_start < char_end <= len(text):
                raise OwnershipError("embedding tokenizer returned invalid text offsets")
            yield char_start, char_end
            if end == len(offsets):
                break
            start = max(start + 1, end - self.overlap)

    def encode(self, texts):
        for text in texts:
            if len(self.tokenizer(text, add_special_tokens=False)["input_ids"]) > self.input_limit:
                raise OwnershipError("query exceeds embedding model token limit")
        vectors = self.model.encode(texts, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        return [_normalize(vector, self.dimensions) for vector in vectors]

    def close(self):
        pass


def _normalize(vector, dimensions):
    values = [float(value) for value in vector]
    if len(values) != dimensions or not all(math.isfinite(value) for value in values):
        raise OwnershipError("embedding contains invalid values or dimensions")
    length = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(length) or length == 0:
        raise OwnershipError("embedding has zero or invalid magnitude")
    return [value / length for value in values]


def _identity(embedder):
    return json.dumps(embedder.identity, sort_keys=True, separators=(",", ":"))


@contextlib.contextmanager
def _embedding(model_dir, provider, native_bin, native_weights):
    if provider == "python":
        if native_bin is not None or native_weights is not None:
            raise OwnershipError("native paths require the native embedding provider")
        embedder = LocalEmbedder(model_dir)
    elif provider == "native":
        if not native_bin or not native_weights:
            raise OwnershipError("native provider requires --native-bin and --native-weights")
        from .history_native import NativeEmbedder
        embedder = NativeEmbedder(model_dir, native_bin, native_weights)
    else:
        raise OwnershipError("unknown embedding provider")
    try:
        yield embedder
    finally:
        embedder.close()


def rebuild(root, conversation_id, model_dir, provider="python", native_bin=None,
            native_weights=None):
    with _embedding(model_dir, provider, native_bin, native_weights) as embedder:
        return _rebuild(root, conversation_id, embedder)


def _append_chunks(connection, embedder, messages, start):
    batch = []
    count = 0

    def flush():
        if not batch:
            return
        vectors = embedder.encode([item[3] for item in batch])
        if len(vectors) != len(batch):
            raise OwnershipError("embedding model returned the wrong number of vectors")
        connection.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                               ((position, begin, end,
                                 struct.pack("<%df" % embedder.dimensions, *vector))
                                for (position, begin, end, _), vector in zip(batch, vectors)))
        batch.clear()

    for position in range(start, len(messages)):
        text = messages[position]["content"]
        for begin, end in embedder.chunks(text):
            batch.append((position, begin, end, text[begin:end]))
            count += 1
            if len(batch) == BATCH_SIZE:
                flush()
    flush()
    return count


def _rebuild(root, conversation_id, embedder):
    directory, conversation_id = history._conversation(root, conversation_id)
    messages, digest = history._snapshot(directory, conversation_id)
    fd, temporary = tempfile.mkstemp(prefix=".history-vectors-", suffix=".sqlite3", dir=directory)
    os.close(fd)
    try:
        connection = sqlite3.connect(temporary)
        try:
            with connection:
                connection.execute("CREATE TABLE metadata (version INTEGER NOT NULL, "
                                   "conversation_id TEXT NOT NULL, digest TEXT NOT NULL, "
                                   "model TEXT NOT NULL)")
                connection.execute("CREATE TABLE chunks (position INTEGER NOT NULL, "
                                   "start INTEGER NOT NULL, end INTEGER NOT NULL, "
                                   "vector BLOB NOT NULL)")
                connection.execute("CREATE TABLE progress (message_count INTEGER NOT NULL)")
                connection.execute("INSERT INTO metadata VALUES (?, ?, ?, ?)",
                                   (INDEX_VERSION, conversation_id, digest, _identity(embedder)))
                connection.execute("INSERT INTO progress VALUES (?)", (len(messages),))
                count = _append_chunks(connection, embedder, messages, 0)
        finally:
            connection.close()
        if history._snapshot(directory, conversation_id)[1] != digest:
            raise OwnershipError("conversation changed during indexing; rebuild again")
        embedder.close()
        embedder.check_model()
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
    return {"conversation_id": conversation_id, "indexed_messages": len(messages),
            "indexed_chunks": count, "model_sha256": embedder.identity["model_sha256"]}


def update(root, conversation_id, model_dir, provider="python", native_bin=None,
           native_weights=None):
    with _embedding(model_dir, provider, native_bin, native_weights) as embedder:
        return _update(root, conversation_id, embedder)


def _update(root, conversation_id, embedder):
    directory, conversation_id = history._conversation(root, conversation_id)
    index = os.path.join(directory, INDEX_NAME)
    if not os.path.lexists(index):
        return _rebuild(root, conversation_id, embedder)
    history._private_index(index)
    messages, digest = history._snapshot(directory, conversation_id)
    temporary = None
    try:
        source = sqlite3.connect(Path(index).as_uri() + "?mode=ro", uri=True)
        try:
            metadata = source.execute(
                "SELECT version, conversation_id, digest, model FROM metadata").fetchall()
            has_progress = source.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='progress'").fetchone()[0]
            if len(metadata) != 1:
                raise OwnershipError("invalid vector index metadata; rebuild it")
            version, indexed_id, old_digest, identity = metadata[0]
            if version != INDEX_VERSION or indexed_id != conversation_id:
                raise OwnershipError("vector index is incompatible; rebuild it")
            if not has_progress or identity != _identity(embedder):
                return _rebuild(root, conversation_id, embedder)
            progress = source.execute("SELECT message_count FROM progress").fetchall()
            if (len(progress) != 1 or type(progress[0][0]) is not int or
                    progress[0][0] < 0):
                raise OwnershipError("invalid vector index progress; rebuild it")
            previous_count = progress[0][0]
            if (previous_count > len(messages) or
                    history._message_digest(messages[:previous_count]) != old_digest):
                return _rebuild(root, conversation_id, embedder)
            if previous_count == len(messages):
                embedder.close()
                embedder.check_model()
                if history._snapshot(directory, conversation_id)[1] != digest:
                    raise OwnershipError("conversation changed during indexing; retry")
                return {"conversation_id": conversation_id, "indexed_messages": len(messages),
                        "indexed_chunks": 0, "model_sha256": embedder.identity["model_sha256"]}
            fd, temporary = tempfile.mkstemp(
                prefix=".history-vectors-", suffix=".sqlite3", dir=directory)
            os.close(fd)
            target = sqlite3.connect(temporary)
            try:
                source.backup(target)
                with target:
                    count = _append_chunks(target, embedder, messages, previous_count)
                    target.execute("UPDATE metadata SET digest = ?", (digest,))
                    target.execute("UPDATE progress SET message_count = ?", (len(messages),))
            finally:
                target.close()
        finally:
            source.close()
        if history._snapshot(directory, conversation_id)[1] != digest:
            raise OwnershipError("conversation changed during indexing; retry")
        embedder.close()
        embedder.check_model()
        fd = os.open(temporary, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, index)
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return {"conversation_id": conversation_id, "indexed_messages": len(messages),
            "indexed_chunks": count, "model_sha256": embedder.identity["model_sha256"]}


def search(root, conversation_id, query, model_dir, limit=10, provider="python",
           native_bin=None, native_weights=None):
    if not isinstance(query, str) or not query.strip() or len(query) > history.MAX_QUERY:
        raise OwnershipError("query must be non-empty and at most %d characters" % history.MAX_QUERY)
    if type(limit) is not int or not 1 <= limit <= history.MAX_RESULTS:
        raise OwnershipError("limit must be between 1 and %d" % history.MAX_RESULTS)
    with _embedding(model_dir, provider, native_bin, native_weights) as embedder:
        return _search(root, conversation_id, query, limit, embedder)


def _search(root, conversation_id, query, limit, embedder):
    directory, conversation_id = history._conversation(root, conversation_id)
    index = os.path.join(directory, INDEX_NAME)
    history._private_index(index)
    messages, digest = history._snapshot(directory, conversation_id)
    connection = sqlite3.connect(Path(index).as_uri() + "?mode=ro", uri=True)
    try:
        metadata = connection.execute(
            "SELECT version, conversation_id, digest, model FROM metadata").fetchall()
        if metadata != [(INDEX_VERSION, conversation_id, digest, _identity(embedder))]:
            raise OwnershipError("vector index is stale or incompatible; rebuild it first")
        query_vector = embedder.encode([query])[0]
        best = {}
        for position, start, end, blob in connection.execute(
                "SELECT position, start, end, vector FROM chunks"):
            if (type(position) is not int or not 0 <= position < len(messages)
                    or type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(messages[position]["content"])
                    or not isinstance(blob, bytes) or len(blob) != embedder.dimensions * 4):
                raise OwnershipError("invalid vector index; rebuild it")
            vector = _normalize(struct.unpack("<%df" % embedder.dimensions, blob),
                                embedder.dimensions)
            score = sum(a * b for a, b in zip(query_vector, vector))
            if position not in best or score > best[position][0]:
                best[position] = (score, start, end)
    finally:
        connection.close()
    if history._snapshot(directory, conversation_id)[1] != digest:
        raise OwnershipError("conversation changed during search; rebuild the vector index")
    embedder.check_model()
    ranked = sorted(best.items(), key=lambda item: (-item[1][0], item[0]))[:limit]
    return {"conversation_id": conversation_id,
            "results": [{"message_index": position, "role": messages[position]["role"],
                         "excerpt": messages[position]["content"][start:end][:history.MAX_EXCERPT],
                         "score": score}
                        for position, (score, start, end) in ranked]}
