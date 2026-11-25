import subprocess
import sys
import unittest
from unittest import mock

from moirai import resources


class ResourceSamplingTests(unittest.TestCase):
    def test_memory_pressure_levels_are_parsed(self):
        for percent, level in ((95, "normal"), (15, "warning"), (5, "critical")):
            with self.subTest(percent=percent), mock.patch.object(
                    resources.subprocess, "run",
                    return_value=mock.Mock(
                        stdout="System-wide memory free percentage: %d%%\n" % percent)):
                self.assertEqual(resources.system_memory(), {
                    "free_percent": percent, "level": level})

    def test_memory_pressure_invalid_output_is_explicit(self):
        with mock.patch.object(resources.subprocess, "run",
                               return_value=mock.Mock(stdout="unknown")):
            with self.assertRaisesRegex(RuntimeError, "did not report"):
                resources.system_memory()

    def test_process_resource_sampling_and_exit_are_distinct(self):
        completed = mock.Mock(
            returncode=0, stdout="  123   4.2  8192\n", stderr="")
        with mock.patch.object(resources.subprocess, "run", return_value=completed):
            self.assertEqual(resources.process_resources(123), {
                "pid": 123, "cpu_percent": 4.2, "rss_kib": 8192})
        with mock.patch.object(resources.subprocess, "run",
                               return_value=mock.Mock(returncode=1)):
            self.assertIsNone(resources.process_resources(123))
        with self.assertRaisesRegex(ValueError, "positive"):
            resources.process_resources(0)

    def test_live_process_sample_is_nonnegative(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
        try:
            sample = resources.process_resources(process.pid)
            self.assertEqual(sample["pid"], process.pid)
            self.assertGreaterEqual(sample["cpu_percent"], 0)
            self.assertGreater(sample["rss_kib"], 0)
        finally:
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
