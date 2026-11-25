"""Local extractive answer support for scoped conversation history."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import tempfile
import time

from . import history
from .ownership import OwnershipError


MAX_QUESTION_CHARS = history.MAX_QUERY
MAX_SPAN_TOKENS = 30
DEFAULT_NULL_MARGIN = 1.0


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
        raise OwnershipError("native evidence source hash metadata is missing") from exc
    if (not isinstance(digest, str) or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)):
        raise OwnershipError("native evidence source hash metadata is invalid")
    return digest


def _load_tokenizer(model_dir):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise OwnershipError(
            "evidence verification requires the optional vector dependencies") from exc
    model_path = os.path.abspath(os.path.expanduser(model_dir))
    if not os.path.isdir(model_path):
        raise OwnershipError("evidence model must be an existing local directory")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError) as exc:
        raise OwnershipError("could not load the local evidence model") from exc
    if (not tokenizer.is_fast or tokenizer.vocab_size != 50265
            or tokenizer.cls_token_id != 0 or tokenizer.sep_token_id != 2):
        raise OwnershipError("evidence model requires a fast tokenizer with offsets")
    return tokenizer


class ExtractiveEvidence:
    """Answers a question only when a local SQuAD2 model finds an extractive span."""

    def __init__(self, model_dir, executable, weights, null_margin=DEFAULT_NULL_MARGIN):
        if (type(null_margin) not in (int, float) or not 0 <= null_margin <= 20):
            raise OwnershipError("evidence null margin must be between 0 and 20")
        self.model_dir = os.path.abspath(os.path.expanduser(model_dir))
        self.null_margin = null_margin
        self.executable = os.path.abspath(os.path.expanduser(executable))
        self.weights = os.path.abspath(os.path.expanduser(weights))
        self.library = str(Path(self.executable).with_name("tinyroberta.metallib"))
        with open(self.weights, "rb") as source:
            header = source.read(64)
            payload_digest = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                payload_digest.update(block)
        model_sha = _source_model_sha(self.model_dir)
        if (len(header) != 64 or header[:8] != b"TINYQA01"
                or header[8:16] != struct.pack("<II", 1, 0)
                or header[16:48].hex() != model_sha
                or header[48:] != payload_digest.digest()[:16]):
            raise OwnershipError("native evidence weights are corrupt or do not match the model")
        self.tokenizer = _load_tokenizer(self.model_dir)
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

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def verify(self, question, results):
        if (not isinstance(question, str) or not question.strip()
                or len(question) > MAX_QUESTION_CHARS):
            raise OwnershipError("evidence question is invalid")
        if not isinstance(results, dict) or not isinstance(results.get("results"), list):
            raise OwnershipError("evidence search results are invalid")
        candidates = []
        for result in results["results"]:
            if not isinstance(result, dict):
                raise OwnershipError("evidence search result is invalid")
            message_index, excerpt = result.get("message_index"), result.get("excerpt")
            if (type(message_index) is not int or not isinstance(excerpt, str)
                    or not excerpt.strip() or len(excerpt) > history.MAX_EXCERPT):
                raise OwnershipError("evidence search result is invalid")
            prediction = self._predict(question, excerpt)
            if prediction is not None:
                candidates.append((prediction["margin"], prediction, message_index, excerpt))
        if not candidates:
            return {"status": "unsupported", "answer": None}
        _, prediction, message_index, excerpt = max(candidates, key=lambda item: item[0])
        quote = excerpt[prediction["start"]:prediction["end"]]
        return {"status": "supported", "answer": quote, "quote": quote,
                "message_index": message_index, "margin": prediction["margin"]}

    def _predict(self, question, context):
        encoded = self.tokenizer(
            question, context, truncation="only_second", max_length=384,
            return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        context_tokens = [index for index, sequence in
                          enumerate(encoded.sequence_ids(0)) if sequence == 1]
        if not context_tokens:
            raise OwnershipError("evidence tokenizer did not expose context offsets")
        logits = self._exchange(encoded["input_ids"])
        starts = logits[0::2]
        ends = logits[1::2]
        null_score = starts[0] + ends[0]
        best = None
        for start in context_tokens:
            for end in context_tokens:
                if end < start or end - start + 1 > MAX_SPAN_TOKENS:
                    continue
                score = starts[start] + ends[end] - null_score
                begin, finish = offsets[start][0], offsets[end][1]
                if begin < 0 or finish <= begin:
                    continue
                if best is None or score > best["margin"]:
                    best = {"start": begin, "end": finish, "margin": score}
        if best is None or best["margin"] < self.null_margin:
            return None
        return best

    def _exchange(self, ids):
        if not ids or len(ids) > 384 or any(
                type(token) is not int or not 0 <= token < 50265 for token in ids):
            raise OwnershipError("evidence tokenizer returned invalid token IDs")
        payload = struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids)
        result = bytearray()
        expected = len(ids) * 2 * 4
        deadline = time.monotonic() + 120
        while payload or len(result) < expected:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._error("timed out")
            readable, writable, _ = select.select(
                [] if payload else [self.process.stdout],
                [self.process.stdin] if payload else [], [], remaining)
            try:
                if writable:
                    count = os.write(self.process.stdin.fileno(), payload)
                    if not count:
                        raise self._error("input closed unexpectedly")
                    payload = payload[count:]
                if readable:
                    block = os.read(self.process.stdout.fileno(), expected - len(result))
                    if not block:
                        raise self._error("exited without complete QA logits")
                    result.extend(block)
            except OSError as exc:
                raise self._error("communication failed (%s)" % exc) from exc
        return list(struct.unpack("<%df" % (len(ids) * 2), result))

    def _error(self, message):
        self.failed = True
        self.stderr.seek(0)
        detail = self.stderr.read(8192).decode("utf-8", errors="replace").strip()
        return OwnershipError("native evidence %s%s" % (
            message, ": " + detail if detail else ""))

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
