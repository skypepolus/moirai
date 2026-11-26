"""The C gateway's model registry must describe the same installs as Python's."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from moirai import model_registry  # noqa: E402
from moirai.server import main  # noqa: E402

C_GATEWAY = os.environ.get("MOIRAI_BIN", os.path.join(ROOT, "build", "moirai"))


def populate(prefix, ids):
    """Create every file the named models need, and nothing for the others."""
    for entry in model_registry.status(prefix):
        if entry["id"] not in ids:
            continue
        files, data = model_registry._paths(entry["_spec"], entry["_precision"], prefix)
        for path in files.values():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write("#!/bin/sh\n")
            os.chmod(path, 0o755)
        for path in data:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write("x")


def python_output(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue(), err.getvalue()


def c_output(*args):
    run = subprocess.run([C_GATEWAY, *args], capture_output=True, text=True, timeout=30)
    return run.returncode, run.stdout, run.stderr


@unittest.skipUnless(os.path.exists(C_GATEWAY), "C gateway is not built")
class RegistryParityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.prefix = os.path.join(self.temp.name, "moirae")

    def test_empty_install(self):
        args = ("--discover", "--prefix", self.prefix)
        self.assertEqual(c_output(*args)[0], python_output(*args)[0])
        self.assertEqual(c_output(*args)[0], 1)

    def test_discovery_matches(self):
        populate(self.prefix, {
            "qwen2.5-32b-q4_k_m", "qwen2.5-32b-fp16", "granite-4.0-h-small-q8_0",
            "bitnet-b1.58-2b-4t", "deepseek-v2-lite-chat-fp16", "rwkv7-1.5b-20260805",
            "jamba-v0.1-q4_k_m", "granite-4.2-30b-q8_0"})
        args = ("--discover", "--prefix", self.prefix)
        py, c = python_output(*args), c_output(*args)
        self.assertEqual((c[0], c[2]), (py[0], py[2]))
        self.assertEqual(json.loads(c[1]), json.loads(py[1]))
        self.assertEqual(list(json.loads(c[1])["models"]), list(json.loads(py[1])["models"]))

    def test_list_matches_ids_state_and_missing_files(self):
        populate(self.prefix, {"qwen2.5-32b-q8_0", "rwkv7-1.5b-20260805"})
        os.remove(os.path.join(self.prefix, "bin", "qwen2.5", "32b", "q8_0",
                               "qwen_kernels.metallib"))
        args = ("--list-models", "--prefix", self.prefix)
        py, c = python_output(*args), c_output(*args)
        self.assertEqual(c[2], py[2])

        def rows(text):
            return [line.split("  [")[0] for line in text.splitlines()]
        self.assertEqual(rows(c[1]), rows(py[1]))


if __name__ == "__main__":
    unittest.main()
