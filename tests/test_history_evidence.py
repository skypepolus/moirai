from pathlib import Path
import tempfile
import unittest
from unittest import mock

from moirai.history_evidence import ExtractiveEvidence, _source_model_sha
from moirai.ownership import OwnershipError


class HistoryEvidenceTests(unittest.TestCase):
    def verifier(self, margin=1.0):
        verifier = ExtractiveEvidence.__new__(ExtractiveEvidence)
        verifier.model_dir = "model"
        verifier.null_margin = margin
        return verifier

    def test_selects_highest_margin_source_and_emits_only_exact_span(self):
        verifier = self.verifier()
        verifier._predict = mock.Mock(side_effect=[
            {"start": 4, "end": 7, "margin": 1.5},
            {"start": 0, "end": 6, "margin": 4.0},
        ])
        result = verifier.verify("question", {"results": [
            {"message_index": 5, "excerpt": "The codename"},
            {"message_index": 8, "excerpt": "Friday noon"},
        ]})
        self.assertEqual(result, {
            "status": "supported", "answer": "Friday", "quote": "Friday",
            "message_index": 8, "margin": 4.0,
        })

    def test_no_supported_span_returns_explicit_unsupported_result(self):
        verifier = self.verifier()
        verifier._predict = mock.Mock(return_value=None)
        self.assertEqual(verifier.verify(
            "question", {"results": [{"message_index": 1, "excerpt": "source"}]}),
            {"status": "unsupported", "answer": None})

    def test_invalid_inputs_are_rejected(self):
        verifier = self.verifier()
        for question, results in (
                ("", {"results": []}),
                ("x" * 4097, {"results": []}),
                ("question", {"results": [{}]})):
            with self.assertRaises(OwnershipError):
                verifier.verify(question, results)

    def test_null_margin_is_validated_before_model_loading(self):
        with mock.patch("moirai.history_evidence._load_tokenizer") as load:
            with self.assertRaisesRegex(OwnershipError, "null margin"):
                ExtractiveEvidence("model", "bin", "weights", 21)
            load.assert_not_called()

    def test_source_hash_uses_manifest_when_checkpoint_is_removed(self):
        digest = "a" * 64
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "aot-manifest.json").write_text(
                '{"source_sha256":{"model.safetensors":"%s"}}' % digest)
            self.assertEqual(_source_model_sha(str(root)), digest)

    def test_native_process_is_registered_and_finished_on_close(self):
            verifier = ExtractiveEvidence.__new__(ExtractiveEvidence)
            verifier.stderr = mock.Mock()
            verifier.failed = False
            verifier.process = mock.Mock()
            process = verifier.process
            verifier.process.returncode = 0
            verifier.process.stdin = mock.Mock()
            verifier.process.stdout = mock.Mock()
            verifier.process.poll.return_value = 0
            verifier.processes = mock.Mock()
            verifier.close()
            verifier.processes.reap.assert_called_once_with(
                process, timeout=10, terminate_timeout=5)


if __name__ == "__main__":
    unittest.main()
