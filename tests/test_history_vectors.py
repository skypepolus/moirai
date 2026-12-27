import json
import contextlib
import hashlib
import io
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evaluate_history_relevance import summarize
from moirai import history, history_vectors
from moirai.conversation import Conversation
from moirai.ownership import OwnershipError


ROOT = Path(__file__).resolve().parents[1]
SESSION = "1234567890ABCDEF"
LIVE_MODEL = os.environ.get("MOIRAI_TEST_EMBEDDING_MODEL")
NATIVE_BIN = os.environ.get("MOIRAI_TEST_MINILM_BIN")
NATIVE_WEIGHTS = os.environ.get("MOIRAI_TEST_MINILM_WEIGHTS")


class FakeEmbedder:
    def __init__(self, path):
        self.path = path
        self.dimensions = 3
        self.identity = {"model_sha256": Path(path).read_text(), "dimensions": 3}

    def check_model(self):
        if Path(self.path).read_text() != self.identity["model_sha256"]:
            raise OwnershipError("embedding model changed")

    def close(self):
        pass

    def chunks(self, text):
        for start in range(0, len(text), 20):
            yield start, min(start + 20, len(text))

    def encode(self, texts):
        return [history_vectors._normalize(
            [1 if "cat" in text or "feline" in text else 0,
             1 if "engine" in text else 0, 0.1], 3) for text in texts]


class VectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.owners = self.root / "owners"
        self.owners.mkdir(mode=0o700)
        self.directory = self.owners / SESSION
        self.directory.mkdir(mode=0o700)
        conversation = Conversation(str(self.owners), SESSION, create=True)
        conversation.data["messages"] = [
            {"role": "user", "content": "cat sleeps " + "x" * 50 + " engine detail"},
            {"role": "assistant", "content": "engine output"},
        ]
        conversation.begin("secret pending feline", True)
        conversation.close()
        self.model = self.root / "model.txt"
        self.model.write_text("model-1")

    def test_relevance_evaluation_counts_retained_sources_and_missing_results(self):
        cases = [
            {"label": "answerable", "source_score": 0.6, "top_score": 0.9},
            {"label": "answerable", "source_score": 0.8, "top_score": 0.8},
            {"label": "answerable", "source_score": None, "top_score": 0.9},
            {"label": "missing", "source_score": 0.7, "top_score": 0.7},
            {"label": "missing", "source_score": 0.4, "top_score": 0.4},
        ]
        self.assertEqual(summarize(cases, 0.7), {
            "answerable_with_source_in_filtered_top_four": 1,
            "answerable_total": 3,
            "missing_with_any_filtered_result": 1,
            "missing_total": 2,
        })

    def test_semantic_search_deduplicates_chunks_and_preserves_fts(self):
        history.rebuild(str(self.owners), SESSION)
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            report = history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            results = history_vectors.search(
                str(self.owners), SESSION, "feline", str(self.model))["results"]
        self.assertGreater(report["indexed_chunks"], report["indexed_messages"])
        self.assertEqual([result["message_index"] for result in results], [0, 1])
        self.assertIn("cat", results[0]["excerpt"])
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertEqual(history.search(str(self.owners), SESSION, "cat")["results"][0]
                         ["message_index"], 0)
        history.rebuild(str(self.owners), SESSION)
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            self.assertEqual(history_vectors.search(
                str(self.owners), SESSION, "feline", str(self.model))["results"][0]
                ["message_index"], 0)
        self.assertEqual(os.stat(self.directory / history_vectors.INDEX_NAME).st_mode & 0o777,
                         0o600)

    def test_cli_dispatches_vector_commands_without_optional_import_for_fts(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"ownership_root": str(self.owners)}))
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = history.main(["--config", str(config), "vector-rebuild", SESSION,
                                       "--model-dir", str(self.model)])
            self.assertEqual(result, 0)
            self.assertGreater(json.loads(output.getvalue())["indexed_chunks"], 0)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = history.main(["--config", str(config), "vector-search", SESSION,
                                       "feline", "--model-dir", str(self.model), "--limit", "1"])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output.getvalue())["results"][0]["message_index"], 0)

    def test_stale_conversation_and_model_require_rebuild(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            self.model.write_text("model-2")
            with self.assertRaisesRegex(OwnershipError, "stale or incompatible"):
                history_vectors.search(str(self.owners), SESSION, "cat", str(self.model))
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
            conversation.data["messages"].pop()
            conversation.save()
            conversation.close()
            with self.assertRaisesRegex(OwnershipError, "stale or incompatible"):
                history_vectors.search(str(self.owners), SESSION, "cat", str(self.model))
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            self.assertEqual(len(history_vectors.search(
                str(self.owners), SESSION, "cat", str(self.model))["results"]), 1)

    def test_failed_rebuild_keeps_previous_index(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            index = self.directory / history_vectors.INDEX_NAME
            before = index.read_bytes()
            with mock.patch.object(FakeEmbedder, "encode", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            self.assertEqual(index.read_bytes(), before)
            self.assertEqual(list(self.directory.glob(".history-vectors-*.sqlite3")), [])

    def test_incremental_update_indexes_only_new_messages_and_recovers_edits(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.update(str(self.owners), SESSION, str(self.model))
            conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
            conversation.data["messages"].append({"role": "user", "content": "new feline"})
            conversation.save()
            conversation.close()
            original = FakeEmbedder.encode
            encoded = []

            def capture(instance, texts):
                encoded.extend(texts)
                return original(instance, texts)

            with mock.patch.object(FakeEmbedder, "encode", capture):
                report = history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertEqual(encoded, ["new feline"])
            self.assertEqual(report["indexed_messages"], 3)
            self.assertEqual(history_vectors.search(
                str(self.owners), SESSION, "feline", str(self.model))["results"][0]
                ["message_index"], 0)
            conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
            conversation.data["messages"][0]["content"] = "changed"
            conversation.save()
            conversation.close()
            with mock.patch.object(FakeEmbedder, "encode", capture):
                history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertIn("changed", encoded)

    def test_failed_incremental_update_preserves_previous_index(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            index = self.directory / history_vectors.INDEX_NAME
            before = index.read_bytes()
            conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
            conversation.data["messages"].append({"role": "user", "content": "new feline"})
            conversation.save()
            conversation.close()
            with mock.patch.object(FakeEmbedder, "encode", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertEqual(index.read_bytes(), before)
            self.assertEqual(list(self.directory.glob(".history-vectors-*.sqlite3")), [])

    def test_incremental_update_rebuilds_legacy_and_changed_model_indexes(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            index = self.directory / history_vectors.INDEX_NAME
            with sqlite3.connect(index) as db:
                db.execute("DROP TABLE progress")
            report = history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertGreater(report["indexed_chunks"], 0)
            with sqlite3.connect(index) as db:
                self.assertEqual(db.execute("SELECT message_count FROM progress").fetchone(), (2,))
            self.model.write_text("model-2")
            report = history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertGreater(report["indexed_chunks"], 0)
            self.assertEqual(history_vectors.search(
                str(self.owners), SESSION, "cat", str(self.model))["results"][0]
                ["message_index"], 0)
            with self.assertRaisesRegex(OwnershipError, "requires --native-bin"):
                history_vectors.rebuild(str(self.owners), SESSION, str(self.model), "native")

    def test_native_source_hash_uses_manifest_without_checkpoint(self):
        from moirai.history_native import _source_model_sha

        digest = "b" * 64
        model = self.root / "metadata-only"
        model.mkdir()
        (model / "aot-manifest.json").write_text(
            '{"source_sha256":{"model.safetensors":"%s"}}' % digest)
        self.assertEqual(_source_model_sha(str(model)), digest)

    def test_incremental_update_rejects_concurrent_history_change(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            index = self.directory / history_vectors.INDEX_NAME
            before = index.read_bytes()
            conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
            conversation.data["messages"].append({"role": "user", "content": "new feline"})
            conversation.save()
            conversation.close()
            snapshot = history._snapshot(str(self.directory), SESSION)
            with mock.patch.object(history, "_snapshot", side_effect=[snapshot, ([], "changed")]):
                with self.assertRaisesRegex(OwnershipError, "changed during indexing"):
                    history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertEqual(index.read_bytes(), before)
            self.assertEqual(list(self.directory.glob(".history-vectors-*.sqlite3")), [])

    def test_invalid_vectors_and_index_are_rejected(self):
        for vector in ([0, 0, 0], [float("nan"), 1, 0], [1, 2]):
            with self.assertRaises(OwnershipError):
                history_vectors._normalize(vector, 3)
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            index = self.directory / history_vectors.INDEX_NAME
            with sqlite3.connect(index) as db:
                db.execute("UPDATE chunks SET vector = ?", (b"bad",))
            with self.assertRaisesRegex(OwnershipError, "invalid vector index"):
                history_vectors.search(str(self.owners), SESSION, "cat", str(self.model))

    def test_rejects_changes_during_search(self):
        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            snapshot = history._snapshot(str(self.directory), SESSION)
            with mock.patch.object(history, "_snapshot", side_effect=[snapshot, ([], "changed")]):
                with self.assertRaisesRegex(OwnershipError, "changed during search"):
                    history_vectors.search(str(self.owners), SESSION, "cat", str(self.model))

    def test_native_provider_selection_and_failure_preserves_index(self):
        from moirai import history_native

        class FakeNative(FakeEmbedder):
            def __init__(self, path, executable, weights):
                super().__init__(path)
                self.identity["provider"] = "native"

        with mock.patch.object(history_vectors, "LocalEmbedder", FakeEmbedder), \
                mock.patch.object(history_native, "NativeEmbedder", FakeNative):
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model))
            index = self.directory / history_vectors.INDEX_NAME
            before = index.read_bytes()
            options = {"provider": "native", "native_bin": "bin", "native_weights": "weights"}
            with self.assertRaisesRegex(OwnershipError, "stale or incompatible"):
                history_vectors.search(str(self.owners), SESSION, "cat", str(self.model), **options)
            with mock.patch.object(FakeNative, "encode", side_effect=OwnershipError("native failed")):
                with self.assertRaisesRegex(OwnershipError, "native failed"):
                    history_vectors.rebuild(str(self.owners), SESSION, str(self.model), **options)
            self.assertEqual(index.read_bytes(), before)
            history_vectors.rebuild(str(self.owners), SESSION, str(self.model), **options)
            with self.assertRaisesRegex(OwnershipError, "stale or incompatible"):
                history_vectors.search(str(self.owners), SESSION, "cat", str(self.model))
            self.assertEqual(history_vectors.search(
                str(self.owners), SESSION, "cat", str(self.model), **options)
                ["results"][0]["message_index"], 0)
            report = history_vectors.update(str(self.owners), SESSION, str(self.model))
            self.assertGreater(report["indexed_chunks"], 0)
            self.assertEqual(history_vectors.search(
                str(self.owners), SESSION, "cat", str(self.model))["results"][0]
                ["message_index"], 0)

    def test_native_embedder_sends_tokenized_texts_as_batches(self):
        from moirai.history_native import NativeEmbedder

        embedder = NativeEmbedder.__new__(NativeEmbedder)
        embedder.tokenizer = mock.Mock(
            side_effect=lambda text, **_: {"input_ids": [101, len(text), 102]})
        embedder.dimensions = 384
        embedder._exchange = mock.Mock(
            side_effect=lambda sequences: [[0.0] * 384 for _ in sequences])
        texts = ["x" * index for index in range(20)]
        self.assertEqual(len(embedder.encode(texts)), 20)
        self.assertEqual(embedder._exchange.call_count, 2)
        self.assertEqual([len(call.args[0]) for call in embedder._exchange.call_args_list],
                         [16, 4])
    @unittest.skipUnless(LIVE_MODEL, "set MOIRAI_TEST_EMBEDDING_MODEL for local model test")
    def test_real_model_incremental_update(self):
        history_vectors.update(str(self.owners), SESSION, LIVE_MODEL)
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        conversation.data["messages"].append(
            {"role": "user", "content": "A telescope observes stars."})
        conversation.save()
        conversation.close()
        report = history_vectors.update(str(self.owners), SESSION, LIVE_MODEL)
        self.assertEqual(report["indexed_messages"], 3)
        self.assertEqual(report["indexed_chunks"], 1)
        results = history_vectors.search(
            str(self.owners), SESSION, "astronomical observation with a telescope",
            LIVE_MODEL)["results"]
        self.assertEqual(results[0]["message_index"], 2)

    def test_native_rejects_mismatched_weights_and_model_configuration(self):
        from moirai.history_native import NativeEmbedder
        model = self.root / "model"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"model")
        weights = self.root / "weights.aot"
        weights.write_bytes(b"MINILM01" + struct.pack("<II", 2, 0) + bytes(48))
        with self.assertRaisesRegex(OwnershipError, "native weights are corrupt"):
            NativeEmbedder(str(model), "unused", str(weights))
        weights.write_bytes(b"MINILM01" + struct.pack("<II", 2, 0) +
                            hashlib.sha256(b"model").digest() +
                            hashlib.sha256(b"").digest()[:16])
        (model / "1_Pooling").mkdir()
        for name in ("config.json", "1_Pooling/config.json", "modules.json",
                     "config_sentence_transformers.json", "sentence_bert_config.json"):
            (model / name).write_text("{}")
        with self.assertRaisesRegex(OwnershipError, "unsupported native MiniLM model"):
            NativeEmbedder(str(model), "unused", str(weights))

    @unittest.skipUnless(LIVE_MODEL and NATIVE_BIN and NATIVE_WEIGHTS,
                         "set local model, native executable and weights")
    def test_real_native_cli_search_and_provider_mismatch(self):
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        conversation.data["messages"] = [
            {"role": "user", "content": "The engine emits control frames."},
            {"role": "assistant", "content": "The feline sleeps on a couch."},
            {"role": "user", "content": ("ordinary words " * 300) + "A telescope observes stars."},
        ]
        conversation.save()
        conversation.close()
        config = self.root / "config.json"
        config.write_text(json.dumps({"ownership_root": str(self.owners)}))
        options = ["--model-dir", LIVE_MODEL, "--provider", "native",
                   "--native-bin", NATIVE_BIN, "--native-weights", NATIVE_WEIGHTS]

        def run(*args):
            return subprocess.run([sys.executable, "-m", "moirai.history", "--config",
                                   str(config), *args], cwd=ROOT, capture_output=True,
                                  text=True, timeout=120)

        build = run("vector-rebuild", SESSION, *options)
        self.assertEqual(build.returncode, 0, build.stderr)
        self.assertGreater(json.loads(build.stdout)["indexed_chunks"], 3)
        for query, expected in (("A cat rests on a sofa.", 1),
                                ("astronomical observation with a telescope", 2)):
            result = run("vector-search", SESSION, query, *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["results"][0]["message_index"], expected)
        result = run("vector-search", SESSION, "cat", "--model-dir", LIVE_MODEL)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stale or incompatible", result.stderr)
        result = run("vector-search", SESSION, "word " * 300, *options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("query exceeds embedding model token limit", result.stderr)
        index = self.directory / history_vectors.INDEX_NAME
        before = index.read_bytes()
        bad_weights = self.root / "bad.aot"
        bad_weights.write_bytes(b"MINILM01" + bytes(56))
        bad_options = options[:-1] + [str(bad_weights)]
        result = run("vector-rebuild", SESSION, *bad_options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("native weights are corrupt", result.stderr)
        self.assertEqual(index.read_bytes(), before)
        bad_binary = self.root / "minilm"
        bad_binary.write_text("#!/bin/sh\necho 'deliberate backend failure' >&2\nexit 1\n")
        bad_binary.chmod(0o700)
        (self.root / "minilm.metallib").write_bytes(b"placeholder")
        bad_options = ["--model-dir", LIVE_MODEL, "--provider", "native",
                       "--native-bin", str(bad_binary), "--native-weights", NATIVE_WEIGHTS]
        result = run("vector-rebuild", SESSION, *bad_options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("deliberate backend failure", result.stderr)
        self.assertEqual(index.read_bytes(), before)

    @unittest.skipUnless(LIVE_MODEL, "set MOIRAI_TEST_EMBEDDING_MODEL for local model test")
    def test_real_model_semantic_search_and_long_messages(self):
        conversation = Conversation(str(self.owners), SESSION, allow_unclean=True)
        conversation.data["messages"] = [
            {"role": "user", "content": "The engine emits control frames."},
            {"role": "assistant", "content": "The feline sleeps on a couch."},
            {"role": "user", "content": ("ordinary words " * 300) + "A telescope observes stars."},
        ]
        conversation.save()
        conversation.close()
        config = self.root / "config.json"
        config.write_text(json.dumps({"ownership_root": str(self.owners)}))

        def run(*args):
            return subprocess.run([sys.executable, "-m", "moirai.history", "--config",
                                   str(config), *args], cwd=ROOT, capture_output=True,
                                  text=True, timeout=120)
        build = run("vector-rebuild", SESSION, "--model-dir", LIVE_MODEL)
        self.assertEqual(build.returncode, 0, build.stderr)
        self.assertGreater(json.loads(build.stdout)["indexed_chunks"], 3)
        query = run("vector-search", SESSION, "A cat rests on a sofa.",
                    "--model-dir", LIVE_MODEL, "--limit", "2")
        self.assertEqual(query.returncode, 0, query.stderr)
        results = json.loads(query.stdout)["results"]
        self.assertEqual(results[0]["message_index"], 1)
        self.assertGreater(results[0]["score"], results[1]["score"])
        query = run("vector-search", SESSION, "astronomical observation with a telescope",
                    "--model-dir", LIVE_MODEL, "--limit", "1")
        self.assertEqual(query.returncode, 0, query.stderr)
        self.assertEqual(json.loads(query.stdout)["results"][0]["message_index"], 2)
        query = run("vector-search", SESSION, "word " * 300, "--model-dir", LIVE_MODEL)
        self.assertNotEqual(query.returncode, 0)
        self.assertIn("query exceeds embedding model token limit", query.stderr)


if __name__ == "__main__":
    unittest.main()
