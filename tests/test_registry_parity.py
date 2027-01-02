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
            "jamba-v0.1-q4_k_m", "granite-4.2-30b-q8_0",
            "granite-4.2-30b-512k-q4_k_m", "qwen3.8-27b-512k-q4_k_m"})
        args = ("--discover", "--prefix", self.prefix)
        py, c = python_output(*args), c_output(*args)
        self.assertEqual((c[0], c[2]), (py[0], py[2]))
        self.assertEqual(json.loads(c[1]), json.loads(py[1]))
        self.assertEqual(list(json.loads(c[1])["models"]), list(json.loads(py[1])["models"]))

    def test_kivi_list_advertises_explicit_compaction(self):
        populate(self.prefix, {"granite-4.2-30b-512k-kivi8-g128-q4_k_m"})
        code, stdout, stderr = c_output("--list-models", "--prefix", self.prefix)
        self.assertEqual(code, 0, stderr)
        row = next(line for line in stdout.splitlines()
                   if line.startswith("granite-4.2-30b-512k-kivi8-g128-q4_k_m "))
        self.assertIn("history_memory", row)
        self.assertIn("compaction", row)

    def install_minilm(self, skip=None):
        for name in ("bin/minilm/minilm", "bin/minilm/minilm.metallib", "weights/all-MiniLM-L6-v2.aot",
                     "models/all-MiniLM-L6-v2/tokenizer.json"):
            if name == skip:
                continue
            path = os.path.join(self.prefix, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write("#!/bin/sh\n")
            os.chmod(path, 0o755)

    def test_a_qwen_model_gets_history_search_when_minilm_is_installed(self):
        ids = {"qwen3.8-27b-q4_k_m", "qwen3.5-27b-fp16", "granite-4.0-h-small-q4_k_m", "qwen2.5-32b-q4_k_m"}
        populate(self.prefix, ids)
        args = ("--discover", "--prefix", self.prefix)
        for skip, expected in ((None, True), ("bin/minilm/minilm.metallib", False),
                               ("models/all-MiniLM-L6-v2/tokenizer.json", False)):
            with self.subTest(skip=skip):
                self.install_minilm(skip)
                py, c = python_output(*args), c_output(*args)
                self.assertEqual(json.loads(c[1]), json.loads(py[1]))
                models = json.loads(py[1])["models"]
                for model in ("qwen3.8-27b-q4_k_m", "qwen3.5-27b-fp16"):
                    self.assertEqual("history_memory" in models[model], expected, model)
                # Granite's takes over ordinary requests and stays a choice; other models have none.
                self.assertNotIn("history_memory", models["granite-4.0-h-small-q4_k_m"])
                self.assertNotIn("history_memory", models["qwen2.5-32b-q4_k_m"])
                if expected:
                    self.assertEqual(models["qwen3.8-27b-q4_k_m"]["history_memory"], {
                        "model_dir": self.prefix + "/models/all-MiniLM-L6-v2", "provider": "native",
                        "native_bin": self.prefix + "/bin/minilm/minilm",
                        "native_weights": self.prefix + "/weights/all-MiniLM-L6-v2.aot"})
                for path in ("bin/minilm/minilm.metallib", "models/all-MiniLM-L6-v2/tokenizer.json"):
                    if os.path.exists(os.path.join(self.prefix, *path.split("/"))):
                        os.remove(os.path.join(self.prefix, *path.split("/")))

    def test_a_qwen_model_gets_compaction_for_managed_conversations_when_its_tokenizers_are_installed(self):
        populate(self.prefix, {"qwen3.8-27b-q4_k_m", "qwen3.5-27b-fp16", "granite-4.0-h-small-q4_k_m"})
        args = ("--discover", "--prefix", self.prefix)
        tokenizer = os.path.join(self.prefix, "models", "qwen3.8-27b", "tokenizer.json")
        vocabulary = os.path.join(self.prefix, "bin", "qwen3.8-27b", "qwen_vocab_aot.bin")
        for installed, expected in (((), False), ((tokenizer,), False), ((vocabulary,), False),
                                    ((tokenizer, vocabulary), True)):
            with self.subTest(installed=[os.path.basename(path) for path in installed]):
                for path in (tokenizer, vocabulary):
                    if os.path.exists(path):
                        os.remove(path)
                for path in installed:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    open(path, "w").close()
                py, c = python_output(*args), c_output(*args)
                self.assertEqual(json.loads(c[1]), json.loads(py[1]))
                models = json.loads(py[1])["models"]
                self.assertEqual("compaction" in models["qwen3.8-27b-q4_k_m"], expected)
                self.assertNotIn("compaction", models["qwen3.5-27b-fp16"], "its own files are not installed")
                self.assertNotIn("compaction", models["granite-4.0-h-small-q4_k_m"])
                if expected:
                    # No context_tokens: the context is the one the installed engine was built with.
                    self.assertEqual(models["qwen3.8-27b-q4_k_m"]["compaction"], {
                        "tokenizer": tokenizer, "aot_vocabulary": vocabulary, "reserve_tokens": 6000,
                        "summary_chunk_chars": 36000, "managed_only": True, "summary_in_session": True,
                        "post_turn_fraction": 0.5,
                        "retrieval": {"mode": "lexical", "limit": 2, "per_turn": True}})

    def test_a_qwen_precision_uses_its_own_tools_and_an_older_install_the_shared_ones(self):
        """moirae builds each Qwen3.5/3.8 precision's session tools with its context limit beside its backend; an install
        from before that has one set for every precision."""
        populate(self.prefix, {"qwen3.8-27b-q4_k_m", "qwen3.8-27b-fp16"})
        args = ("--discover", "--prefix", self.prefix)
        names = ("qwen3_5_session_create", "qwen3_5_input_frontend", "qwen3_5_output_frontend", "qwen3_5_shutdown")
        family = os.path.join(self.prefix, "bin", "qwen3.8-27b")

        def tool_paths(output):
            model = json.loads(output)["models"]["qwen3.8-27b-q4_k_m"]
            return [model["session_create"], model["input_frontend"], model["output_frontend"], model["shutdown"]]

        for layout in ("own", "shared", "both"):
            with self.subTest(layout=layout):
                for name in names:
                    for path in (os.path.join(family, name), os.path.join(family, "q4_k_m", name)):
                        if os.path.exists(path):
                            os.remove(path)
                if layout in ("shared", "both"):
                    for name in names:
                        with open(os.path.join(family, name), "w") as handle:
                            handle.write("#!/bin/sh\n")
                        os.chmod(os.path.join(family, name), 0o755)
                if layout in ("own", "both"):
                    for name in names:
                        with open(os.path.join(family, "q4_k_m", name), "w") as handle:
                            handle.write("#!/bin/sh\n")
                        os.chmod(os.path.join(family, "q4_k_m", name), 0o755)
                py, c = python_output(*args), c_output(*args)
                self.assertEqual(json.loads(c[1]), json.loads(py[1]))
                found = tool_paths(py[1])
                expected = ({"own": "q4_k_m", "both": "q4_k_m", "shared": None}[layout])
                for name, path in zip(names, found):
                    self.assertEqual(path, os.path.join(family, expected, name) if expected else os.path.join(family, name))

    def test_extended_granite_compaction_matches_in_both_registries(self):
        populate(self.prefix, {"granite-4.2-30b-512k-q4_k_m",
                               "granite-4.2-30b-512k-kivi8-g128-q4_k_m"})
        tokenizer = os.path.join(
            self.prefix, "models", "granite-4.2-30b", "tokenizer.json")
        os.makedirs(os.path.dirname(tokenizer), exist_ok=True)
        open(tokenizer, "w").close()
        py, c = python_output("--discover", "--prefix", self.prefix), \
            c_output("--discover", "--prefix", self.prefix)
        self.assertEqual(json.loads(c[1]), json.loads(py[1]))
        models = json.loads(py[1])["models"]
        compaction = models["granite-4.2-30b-512k-q4_k_m"]["compaction"]
        self.assertEqual(models["granite-4.2-30b-512k-kivi8-g128-q4_k_m"]["compaction"],
                         compaction)
        self.assertEqual(compaction["context_tokens"], 524288)
        self.assertEqual(compaction["reserve_tokens"], 262144)
        self.assertEqual(compaction["post_turn_fraction"], 0.5)

    def test_extended_qwen_compaction_matches_in_both_registries(self):
        original = "qwen3.8-27b-512k-q4_k_m"
        packed = "qwen3.8-27b-512k-kivi8-g128-q4_k_m"
        populate(self.prefix, {original, packed})
        tokenizer = os.path.join(
            self.prefix, "models", "qwen3.8-27b", "tokenizer.json")
        os.makedirs(os.path.dirname(tokenizer), exist_ok=True)
        open(tokenizer, "w").close()
        py, c = python_output("--discover", "--prefix", self.prefix), \
            c_output("--discover", "--prefix", self.prefix)
        self.assertEqual(json.loads(c[1]), json.loads(py[1]))
        config = json.loads(py[1])
        model = config["models"][original]
        compressed = config["models"][packed]
        self.assertEqual(config["default_model"], original)
        self.assertEqual(compressed["compaction"], model["compaction"])
        self.assertEqual(compressed["chat_template"], "qwen3.8-27b-512k-kivi8-g128")
        self.assertIn("/qwen3.8-27b-512k-kivi8-g128/q4_k_m/", compressed["backend"])
        self.assertEqual(model["chat_template"], "qwen3.8-27b-512k")
        self.assertEqual(model["compaction"]["context_tokens"], 524288)
        self.assertEqual(model["compaction"]["reserve_tokens"], 262144)
        self.assertEqual(model["compaction"]["post_turn_fraction"], 0.5)
        os.remove(compressed["backend"])
        for run in (python_output, c_output):
            self.assertEqual(list(json.loads(run("--discover", "--prefix", self.prefix)[1])["models"]), [original])

    def test_muse_compaction_matches_at_half_of_its_1m_context(self):
        ordinary = "muse-glimmer-1.5-30b-q4_k"
        packed = "muse-glimmer-1.5-30b-kivi8-g128-q4_k"
        coded = "muse-glimmer-1.5-30b-w4a8-q4_k"
        populate(self.prefix, {ordinary, packed, coded})
        tokenizer = os.path.join(
            self.prefix, "models", "muse-glimmer-1.5-30b", "tokenizer.json")
        os.makedirs(os.path.dirname(tokenizer), exist_ok=True)
        open(tokenizer, "w").close()
        py, c = python_output("--discover", "--prefix", self.prefix), \
            c_output("--discover", "--prefix", self.prefix)
        self.assertEqual(json.loads(c[1]), json.loads(py[1]))
        config = json.loads(py[1])
        self.assertEqual(config["default_model"], ordinary)
        models = config["models"]
        compaction = models[ordinary]["compaction"]
        self.assertEqual(models[packed]["compaction"], compaction)
        self.assertIn("/muse-glimmer-1.5-30b-kivi8-g128/q4_k/", models[packed]["backend"])
        self.assertIn("/muse-glimmer-1.5-30b-kivi8-g128/q4_k/", models[packed]["input_frontend"])
        self.assertEqual(list(models), [ordinary, packed, coded])
        self.assertEqual(models[coded]["compaction"], compaction)
        self.assertEqual(models[coded]["chat_template"], "muse-glimmer-1.5-30b-w4a8")
        self.assertIn("/muse-glimmer-1.5-30b-w4a8/q4_k/", models[coded]["backend"])
        self.assertIn("/muse-glimmer-1.5-30b-w4a8/q4_k/", models[coded]["input_frontend"])
        self.assertEqual(compaction["context_tokens"], 1048576)
        self.assertEqual(compaction["reserve_tokens"], 524288)
        self.assertEqual(compaction["post_turn_fraction"], 0.5)
        self.assertTrue(compaction["summary_in_session"])

        os.remove(models[packed]["backend"])
        for run in (python_output, c_output):
            self.assertEqual(list(json.loads(run("--discover", "--prefix", self.prefix)[1])["models"]),
                             [ordinary, coded])
        os.remove(models[coded]["backend"])
        for run in (python_output, c_output):
            self.assertEqual(list(json.loads(run("--discover", "--prefix", self.prefix)[1])["models"]),
                             [ordinary])

    def test_a_qwen_precision_without_tools_in_either_place_is_missing_them(self):
        populate(self.prefix, {"qwen3.8-27b-q4_k_m"})
        family = os.path.join(self.prefix, "bin", "qwen3.8-27b", "q4_k_m")
        os.remove(os.path.join(family, "qwen3_5_input_frontend"))
        args = ("--list-models", "--prefix", self.prefix)
        py, c = python_output(*args), c_output(*args)
        self.assertEqual(c[2], py[2])
        line = [line for line in py[1].splitlines() if line.startswith("qwen3.8-27b-q4_k_m")][0]
        self.assertIn("missing qwen3_5_input_frontend", line)
        self.assertEqual([l.split("  [")[0] for l in c[1].splitlines() if l.startswith("qwen3.8-27b-q4_k_m")],
                         [line.split("  [")[0]])    # the C gateway lists fewer features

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
