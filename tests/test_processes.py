import subprocess
import sys
import unittest

from moirai.processes import ProcessRegistry


class ProcessRegistryTests(unittest.TestCase):
    def test_registers_and_reaps_clean_process(self):
        registry = ProcessRegistry()
        process = registry.register(
            "worker", subprocess.Popen([sys.executable, "-c", "pass"]))
        self.assertTrue(registry.reap(process))
        record = registry.snapshot()[0]
        self.assertEqual(record["role"], "worker")
        self.assertEqual(record["pid"], process.pid)
        self.assertFalse(record["running"])
        self.assertTrue(record["clean"])
        self.assertEqual(record["status"], 0)

    def test_nonzero_and_forced_termination_are_not_clean(self):
        registry = ProcessRegistry()
        failed = registry.register(
            "failed", subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"]))
        self.assertFalse(registry.reap(failed))
        stuck = registry.register(
            "stuck", subprocess.Popen([sys.executable, "-c",
                                       "import time; time.sleep(60)"]))
        self.assertFalse(registry.reap(stuck, timeout=0.01, terminate_timeout=0.1))
        self.assertFalse(stuck.poll() is None)
        self.assertEqual([record["clean"] for record in registry.snapshot()],
                         [False, False])


if __name__ == "__main__":
    unittest.main()
