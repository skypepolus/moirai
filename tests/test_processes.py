import subprocess
import sys
import unittest
from unittest import mock

from moirai.processes import ProcessRegistry, global_snapshot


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

    def test_snapshot_adds_resource_data_only_for_running_children(self):
        registry = ProcessRegistry()
        process = mock.Mock(pid=123)
        process.poll.return_value = None
        registry.register("backend", process)
        sample = {"pid": 123, "cpu_percent": 1.0, "rss_kib": 10}
        with mock.patch("moirai.processes.resources.process_resources",
                        return_value=sample):
            self.assertEqual(registry.snapshot()[0]["resource"], sample)
        process.poll.return_value = 0
        self.assertIsNone(registry.snapshot()[0]["resource"])

    def test_global_snapshot_labels_registries_without_commands_or_env(self):
        registry = ProcessRegistry()
        registry.set_label("test:secret-free")
        process = mock.Mock(pid=123)
        process.poll.return_value = 0
        registry.register("worker", process)
        records = global_snapshot()
        matching = [record for record in records
                    if record["registry"] == "test:secret-free"]
        self.assertEqual(len(matching), 1)
        self.assertNotIn("command", matching[0])
        self.assertNotIn("env", matching[0])


if __name__ == "__main__":
    unittest.main()
