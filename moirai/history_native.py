"""Moirai adapter for Moirae's local MiniLM Metal embedding process."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import tempfile
import time

from .history_vectors import LocalEmbedder, _fingerprint, _normalize
from .ownership import OwnershipError


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_model_sha(model_dir):
    source = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(source):
        return _sha256(source)
    try:
        with open(os.path.join(model_dir, "aot-manifest.json"), encoding="utf-8") as stream:
            manifest = json.load(stream)
        digest = manifest["source_sha256"]["model.safetensors"]
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise OwnershipError("native model source hash metadata is missing") from exc
    if (not isinstance(digest, str) or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)):
        raise OwnershipError("native model source hash metadata is invalid")
    return digest


class NativeEmbedder(LocalEmbedder):
    def __init__(self, model_dir, executable, weights):
        self.path, fingerprint = _fingerprint(model_dir)
        self.executable = os.path.abspath(os.path.expanduser(executable))
        self.weights = os.path.abspath(os.path.expanduser(weights))
        self.library = str(Path(self.executable).with_name("minilm.metallib"))
        with open(self.weights, "rb") as source:
            header = source.read(64)
            payload_digest = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                payload_digest.update(block)
        model_sha = _source_model_sha(self.path)
        if (len(header) != 64 or header[:8] != b"MINILM01" or
                header[8:16] != struct.pack("<II", 2, 0) or
                header[16:48].hex() != model_sha or
                header[48:] != payload_digest.digest()[:16]):
            raise OwnershipError("native weights are corrupt or do not match the selected MiniLM model")
        def config(name):
            with open(os.path.join(self.path, name), encoding="utf-8") as source:
                return json.load(source)

        model_config = config("config.json")
        expected = {
            "model_type": "bert", "hidden_size": 384, "intermediate_size": 1536,
            "num_hidden_layers": 6, "num_attention_heads": 12, "vocab_size": 30522,
            "max_position_embeddings": 512, "type_vocab_size": 2, "hidden_act": "gelu",
            "layer_norm_eps": 1e-12, "position_embedding_type": "absolute",
        }
        pooling = config("1_Pooling/config.json")
        modules = config("modules.json")
        types = ["sentence_transformers.models.Transformer",
                 "sentence_transformers.models.Pooling",
                 "sentence_transformers.models.Normalize"]
        sentence_config = config("config_sentence_transformers.json")
        transformer_config = config("sentence_bert_config.json")
        if (not isinstance(model_config, dict) or
                any(model_config.get(key) != value for key, value in expected.items()) or
                not isinstance(pooling, dict) or
                pooling.get("word_embedding_dimension") != 384 or
                pooling.get("pooling_mode_mean_tokens") is not True or
                any(pooling.get(key, False) is not False for key in
                    ("pooling_mode_cls_token", "pooling_mode_max_tokens",
                     "pooling_mode_mean_sqrt_len_tokens", "pooling_mode_weightedmean_tokens",
                     "pooling_mode_lasttoken")) or
                not isinstance(modules, list) or
                [item.get("type") if isinstance(item, dict) else None for item in modules] != types or
                [item.get("path") for item in modules] != ["", "1_Pooling", "2_Normalize"] or
                not isinstance(transformer_config, dict) or
                transformer_config.get("max_seq_length") != 256 or
                not isinstance(sentence_config, dict) or
                sentence_config.get("default_prompt_name") is not None):
            raise OwnershipError("unsupported native MiniLM model configuration")
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise OwnershipError(
                "native semantic search requires the optional requirements-vector.txt dependencies") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False, use_fast=True)
        if (not self.tokenizer.is_fast or self.tokenizer.vocab_size != 30522 or
                self.tokenizer.num_special_tokens_to_add(False) != 2 or
                self.tokenizer.cls_token_id != 101 or self.tokenizer.sep_token_id != 102):
            raise OwnershipError("native MiniLM requires a compatible fast WordPiece tokenizer")
        self.dimensions = 384
        self.input_limit = 254
        self.window = 64
        self.overlap = 16
        self.identity = {
            "provider": "moirae-minilm-metal-v1",
            "model_sha256": fingerprint,
            "executable_sha256": _sha256(self.executable),
            "library_sha256": _sha256(self.library),
            "weights_sha256": _sha256(self.weights),
            "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"),
            "dimensions": self.dimensions,
            "input_limit": self.input_limit,
            "window": self.window,
            "overlap": self.overlap,
        }
        self.check_model()
        self.stderr = tempfile.TemporaryFile()
        self.process = None
        self.failed = False
        try:
            self.process = subprocess.Popen(
                [self.executable, "--weights", self.weights, "--library", self.library],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, bufsize=0)
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
        except OSError:
            self.close()
            raise

    def check_model(self):
        if (_fingerprint(self.path)[1] != self.identity["model_sha256"] or
                _sha256(self.executable) != self.identity["executable_sha256"] or
                _sha256(self.library) != self.identity["library_sha256"] or
                _sha256(self.weights) != self.identity["weights_sha256"]):
            raise OwnershipError("native embedding model or runtime changed; rebuild the vector index")

    def _error(self, message):
        self.failed = True
        self.stderr.seek(0)
        detail = self.stderr.read(8192).decode("utf-8", errors="replace").strip()
        return OwnershipError("native MiniLM %s%s" % (message, ": " + detail if detail else ""))

    def _exchange(self, sequences):
        if not sequences or len(sequences) > 16:
            raise OwnershipError("native MiniLM batch must contain 1-16 sequences")
        payload = bytearray(struct.pack("<II", 0, len(sequences)))
        for ids in sequences:
            payload.extend(struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids))
        result = bytearray()
        deadline = time.monotonic() + 60
        expected = len(sequences) * self.dimensions * 4
        while payload or len(result) < expected:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._error("timed out")
            reads = [] if payload else [self.process.stdout]
            writes = [self.process.stdin] if payload else []
            readable, writable, _ = select.select(reads, writes, [], remaining)
            try:
                if writable:
                    count = os.write(self.process.stdin.fileno(), payload)
                    if not count:
                        raise self._error("input closed unexpectedly")
                    payload = payload[count:]
                if readable:
                    block = os.read(self.process.stdout.fileno(), expected - len(result))
                    if not block:
                        raise self._error("exited without a complete embedding")
                    result.extend(block)
            except OSError as exc:
                raise self._error("communication failed (%s)" % exc) from exc
        values = struct.unpack("<%df" % (len(sequences) * self.dimensions), result)
        return [_normalize(values[index * self.dimensions:(index + 1) * self.dimensions],
                           self.dimensions)
                for index in range(len(sequences))]

    def encode(self, texts):
        batches = []
        for text in texts:
            ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
            if len(ids) > 256:
                raise OwnershipError("query exceeds embedding model token limit")
            if (len(ids) < 2 or ids[0] != 101 or ids[-1] != 102 or
                    any(type(token) is not int or not 0 <= token < 30522 for token in ids)):
                raise OwnershipError("native MiniLM tokenizer returned invalid token IDs")
            batches.append(ids)
        vectors = []
        for start in range(0, len(batches), 16):
            vectors.extend(self._exchange(batches[start:start + 16]))
        return vectors

    def close(self):
        process = self.process
        if process is None:
            self.stderr.close()
            return
        self.process = None
        if process.stdin:
            process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        error = None
        if process.returncode and not self.failed:
            error = self._error("exited with status %d" % process.returncode)
        if process.stdout:
            process.stdout.close()
        self.stderr.close()
        if error:
            raise error
