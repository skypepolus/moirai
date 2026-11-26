import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.analyze_gateways import percentile  # noqa: E402


class BenchmarkAnalysisTests(unittest.TestCase):
    def test_percentile_and_small_sample_are_deterministic(self):
        values = [1, 2, 3, 4, 5]
        self.assertEqual(percentile(values, 50), 3)
        self.assertEqual(percentile(values, 95), 5)
        self.assertIsNone(percentile([], 50))

    def test_checked_in_report_has_both_implementations(self):
        report = json.loads(
            (ROOT / "benchmarks/results/phase14-synthetic-report.json").read_text())
        self.assertEqual(report["noise_percent"], 10.0)
        workloads = {item["workload"] for item in report["comparisons"]}
        self.assertEqual(
            workloads,
            {"health", "readiness", "chat", "reuse", "stream", "large",
             "tool", "mcp", "history", "disconnect"})
        for comparison in report["comparisons"]:
            self.assertEqual(comparison["python"]["runs"], 10)
            self.assertEqual(comparison["c"]["runs"], 10)

    def test_proteus_experiment_remains_optional(self):
        report = (ROOT / "benchmarks/results/proteus-experiment.md").read_text()
        self.assertIn("not justified as a default dependency", report)
        self.assertIn("Apple arm64", report)


if __name__ == "__main__":
    unittest.main()
