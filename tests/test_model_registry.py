"""Model registry: layout, discovery, capabilities and the discovery CLI."""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai import compaction, config as moirai_config, model_registry  # noqa: E402
from moirai.chat_templates import CATALOG, capabilities  # noqa: E402
from moirai.server import main  # noqa: E402

MOIRAE = ROOT.parent / "moirae"


def install(prefix, spec, precision, kernels=True, weights=True):
    """Create stub files for one model so discovery sees it as installed."""
    files, data = model_registry._paths(spec, precision, str(prefix))
    for path in files.values():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("#!/bin/sh\n")
        os.chmod(path, 0o755)
    for path in data:
        is_kernels = path.endswith(".metallib")
        if (is_kernels and not kernels) or (not is_kernels and not weights):
            continue
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"x")


def spec_for(template):
    return next(spec for spec in model_registry.MODELS if spec["template"] == template)


class RegistryTests(unittest.TestCase):
    def test_every_served_catalog_template_is_registered(self):
        self.assertEqual(model_registry.unregistered_templates(), [])
        for spec in model_registry.MODELS:
            self.assertIn(spec["template"], CATALOG)
        self.assertLessEqual(model_registry.NOT_SERVED, set(CATALOG))

    def test_model_ids_are_unique_and_precisions_are_known(self):
        ids = []
        for entry in model_registry.status("/nonexistent"):
            ids.append(entry["id"])
            self.assertIn(entry["_precision"], model_registry.KNOWN_PRECISIONS)
        self.assertEqual(len(ids), len(set(ids)))

    def test_layout_matches_the_makefile_rules(self):
        makefile = MOIRAE / "Makefile"
        if not makefile.is_file():
            self.skipTest("moirae checkout not available")
        text = makefile.read_text()
        by_template = {spec["template"]: spec for spec in model_registry.MODELS}
        expected = {  # Makefile rule prefix -> (template, build directory)
            "granite_8b": ("granite-4.2-8b", "granite-4.2/8b"),
            "granite_8b_transmla": (
                "granite-4.2-8b-transmla", "granite-4.2/8b-transmla"),
            "granite_30b": ("granite-4.2-30b", "granite-4.2/30b"),
            "granite_30b_512k": ("granite-4.2-30b-512k", "granite-4.2/30b-512k"),
            "granite_30b_512k_kivi8_g128": (
                "granite-4.2-30b-512k-kivi8-g128", "granite-4.2/30b-512k-kivi8-g128"),
            "r1_llama_70b": ("deepseek-r1-distill-llama-70b",
                             "deepseek-r1-distill-llama-70b"),
            "qwen_72b": ("qwen2.5-72b", "qwen2.5/72b"),
            "granite_h": ("granite-4.0-h-small", "granite-4.0-h-small"),
            "codestral": ("mamba-codestral-7b", "mamba-codestral-7b"),
            "zamba2": ("zamba2-7b-instruct", "zamba2-7b-instruct"),
            "jamba": ("jamba-v0.1", "jamba-v0.1"),
            "bitnet": ("bitnet-b1.58-2b-4t", "bitnet-b1.58-2b-4t"),
            "falcon3": ("falcon3-10b-instruct-1.58bit", "falcon3-10b-instruct-1.58bit"),
        }
        rules = {}  # rule prefix -> (build directory, program prefix)
        for name, build_dir, prefix in re.findall(
                r"DENSE_RULES,(\w+),\w+,build/([^,]+),(\w+),", text):
            rules[name] = (build_dir, prefix)
        for name, build_dir in re.findall(r"MAMBA_RULES,(\w+),build/([^,]+),", text):
            rules[name] = (build_dir, name)
        for name, build_dir in re.findall(r"BITNET_RULES,(\w+),([^,]+),", text):
            rules[name] = (build_dir, name)
        for rule, (template, directory) in expected.items():
            with self.subTest(rule=rule):
                self.assertIn(rule, rules)
                build_dir, prefix = rules[rule]
                spec = by_template[template]
                self.assertEqual(spec["tools_dir"], build_dir)
                self.assertEqual(spec["backend_dir"], build_dir)
                self.assertEqual(spec["tools"]["session_create"], prefix + "_session_create")
                self.assertEqual(spec["tools"]["input_frontend"], prefix + "_input_frontend")
                self.assertEqual(spec["backend"], prefix + "_backend")
        # Families with hand-written rules name their programs literally.
        for template in ("qwen2.5-32b", "deepseek-r1-distill-qwen-32b",
                         "deepseek-v2-lite-chat", "kanana-2-30b-a3b-instruct"):
            spec = by_template[template]
            for name in list(spec["tools"].values()) + [spec["backend"]]:
                with self.subTest(template=template, program=name):
                    self.assertIn(name, text)

    def test_built_programs_match_the_registry(self):
        build = MOIRAE / "build"
        if not build.is_dir():
            self.skipTest("moirae build tree not available")
        checked = 0
        for spec in model_registry.MODELS:
            precision_tools = (model_registry.CATALOG.get(spec["template"], {}).get("style") == "qwen3_5"
                               or spec.get("precision_tools"))
            # Profiles with a precision-specific context or cache keep tools beside their backend.
            tool_dirs = ([build / spec["backend_dir"] / precision for precision in spec["precisions"]]
                         if precision_tools
                         else [build / spec["tools_dir"]])
            for tools_dir in tool_dirs:
                # Only families that were actually built are checked.
                if not any((tools_dir / name).is_file() for name in spec["tools"].values()):
                    continue
                for name in spec["tools"].values():
                    with self.subTest(template=spec["template"], dir=str(tools_dir), program=name):
                        self.assertTrue((tools_dir / name).is_file())
                        checked += 1
        self.assertGreater(checked, 0)

    def test_muse_uses_precision_frontends_and_text_assets(self):
        spec = spec_for("muse-glimmer-1.5-30b")
        files, data = model_registry._paths(spec, "q4_k", "/prefix")
        self.assertEqual(files["input_frontend"],
                         "/prefix/bin/muse-glimmer-1.5-30b/q4_k/muse_input_frontend")
        self.assertEqual(files["output_frontend"],
                         "/prefix/bin/muse-glimmer-1.5-30b/q4_k/muse_output_frontend")
        self.assertIn(
            "/prefix/bin/muse-glimmer-1.5-30b/muse_vocab_aot.bin", data)
        self.assertIn(
            "/prefix/bin/muse-glimmer-1.5-30b/muse_glimmer_vision_aot.bin",
            data)
        self.assertTrue(capabilities(spec["template"])["vision"])
        self.assertEqual(spec["precisions"], ("q4_k",))


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="moirai-reg-")
        self.addCleanup(self.directory.cleanup)
        self.prefix = self.directory.name

    def test_nothing_is_discovered_without_an_install(self):
        self.assertEqual(model_registry.discover(self.prefix), {})

    def test_installed_models_are_discovered_with_exact_paths(self):
        install(self.prefix, spec_for("granite-4.2-8b"), "q4_k_m")
        install(self.prefix, spec_for("falcon3-10b-instruct-1.58bit"), "fp16")
        models = model_registry.discover(self.prefix)
        self.assertEqual(set(models), {"granite-4.2-8b-q4_k_m",
                                       "falcon3-10b-instruct-1.58bit"})
        granite = models["granite-4.2-8b-q4_k_m"]
        self.assertEqual(granite["chat_template"], "granite-4.2-8b")
        self.assertEqual(granite["backend"],
                         "%s/bin/granite-4.2/8b/q4_k_m/granite_backend" % self.prefix)
        self.assertEqual(granite["input_frontend"],
                         "%s/bin/granite-4.2/8b/q4_k_m/granite_input_frontend" % self.prefix)

    def test_extended_granite_reuses_the_30b_assets_and_compacts_at_half_context(self):
        install(self.prefix, spec_for("granite-4.2-30b-512k"), "q4_k_m")
        kivi = "granite-4.2-30b-512k-kivi8-g128"
        install(self.prefix, spec_for(kivi), "q4_k_m", weights=False)
        tokenizer = Path(self.prefix, "models", "granite-4.2-30b", "tokenizer.json")
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.write_text("{}")
        models = model_registry.discover(self.prefix)
        config = models["granite-4.2-30b-512k-q4_k_m"]
        compressed = models[kivi + "-q4_k_m"]
        self.assertEqual(compressed["chat_template"], kivi)
        self.assertEqual(compressed["backend"],
                         "%s/bin/granite-4.2/30b-512k-kivi8-g128/q4_k_m/granite_backend" % self.prefix)
        self.assertEqual(compressed["compaction"], config["compaction"])
        live = compressed["compaction"]
        self.assertTrue(live["summary_in_session"])
        self.assertTrue(live["managed_only"])
        self.assertFalse(compaction.post_turn_needed(live, 262143, 524288))
        self.assertTrue(compaction.post_turn_needed(live, 262144, 524288))
        self.assertEqual(config["backend"],
                         "%s/bin/granite-4.2/30b-512k/q4_k_m/granite_backend" % self.prefix)
        self.assertTrue(config["compaction"]["tokenizer"].endswith(
            "/models/granite-4.2-30b/tokenizer.json"))
        self.assertTrue(config["compaction"]["aot_vocabulary"].endswith(
            "/bin/granite-4.2/30b/qwen_vocab_aot.bin"))
        self.assertEqual(config["compaction"]["context_tokens"], 524288)
        self.assertEqual(config["compaction"]["reserve_tokens"], 262144)
        self.assertEqual(config["compaction"]["post_turn_fraction"], 0.5)

    def test_transmla_granite_reuses_the_8b_tokenizer_and_template_assets(self):
        install(
            self.prefix, spec_for("granite-4.2-8b-transmla"), "fp16"
        )
        tokenizer = Path(
            self.prefix, "models", "granite-4.2-8b", "tokenizer.json"
        )
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.write_text("{}")
        config = model_registry.discover(self.prefix)[
            "granite-4.2-8b-transmla-fp16"
        ]
        self.assertEqual(
            config["chat_template"], "granite-4.2-8b-transmla"
        )
        self.assertTrue(
            config["compaction"]["tokenizer"].endswith(
                "/models/granite-4.2-8b/tokenizer.json"
            )
        )
        self.assertTrue(
            config["compaction"]["aot_vocabulary"].endswith(
                "/bin/granite-4.2/8b-transmla/qwen_vocab_aot.bin"
            )
        )

    def test_muse_is_discoverable_with_its_precision_frontends(self):
        install(self.prefix, spec_for("muse-glimmer-1.5-30b"), "q4_k")
        tokenizer = Path(
            self.prefix, "models", "muse-glimmer-1.5-30b", "tokenizer.json")
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.write_text("{}")
        config = model_registry.discover(self.prefix)["muse-glimmer-1.5-30b-q4_k"]
        self.assertEqual(config["chat_template"], "muse-glimmer-1.5-30b")
        self.assertEqual(
            config["input_frontend"],
            "%s/bin/muse-glimmer-1.5-30b/q4_k/muse_input_frontend" % self.prefix)
        self.assertEqual(
            config["output_frontend"],
            "%s/bin/muse-glimmer-1.5-30b/q4_k/muse_output_frontend" % self.prefix)
        self.assertEqual(config["compaction"]["context_tokens"], 1048576)
        self.assertEqual(config["compaction"]["reserve_tokens"], 524288)
        self.assertEqual(config["compaction"]["post_turn_fraction"], 0.5)
        self.assertTrue(config["compaction"]["summary_in_session"])

    def test_muse_requires_its_vision_aot(self):
        spec = spec_for("muse-glimmer-1.5-30b")
        install(self.prefix, spec, "q4_k")
        profiles = ("muse-glimmer-1.5-30b-kivi8-g128", "muse-glimmer-1.5-30b-w4a8")
        for profile in profiles:
            install(self.prefix, spec_for(profile), "q4_k", weights=False)
            self.assertIn(profile + "-q4_k", model_registry.discover(self.prefix))
        vision = (Path(self.prefix) / "bin" / "muse-glimmer-1.5-30b" /
                  "muse_glimmer_vision_aot.bin")
        vision.unlink()
        models = model_registry.discover(self.prefix)
        self.assertNotIn("muse-glimmer-1.5-30b-q4_k", models)
        for profile in profiles:
            self.assertNotIn(profile + "-q4_k", models)

    def test_extended_qwen_reuses_the_27b_assets_and_compacts_at_half_context(self):
        install(self.prefix, spec_for("qwen3.8-27b-512k"), "q4_k_m")
        tokenizer = Path(self.prefix, "models", "qwen3.8-27b", "tokenizer.json")
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.write_text("{}")
        config = model_registry.discover(self.prefix)["qwen3.8-27b-512k-q4_k_m"]
        self.assertEqual(config["chat_template"], "qwen3.8-27b-512k")
        self.assertEqual(config["backend"],
                         "%s/bin/qwen3.8-27b-512k/q4_k_m/qwen3_5_backend" % self.prefix)
        self.assertEqual(config["session_create"],
                         "%s/bin/qwen3.8-27b-512k/q4_k_m/qwen3_5_session_create" % self.prefix)
        self.assertTrue(config["compaction"]["tokenizer"].endswith(
            "/models/qwen3.8-27b/tokenizer.json"))
        self.assertTrue(config["compaction"]["aot_vocabulary"].endswith(
            "/bin/qwen3.8-27b/qwen_vocab_aot.bin"))
        self.assertEqual(config["compaction"]["context_tokens"], 524288)
        self.assertEqual(config["compaction"]["reserve_tokens"], 262144)
        self.assertEqual(config["compaction"]["post_turn_fraction"], 0.5)

    def test_a_backend_without_its_kernels_or_weights_is_not_installed(self):
        spec = spec_for("mamba-codestral-7b")
        install(self.prefix, spec, "q4_k_m", kernels=False)
        install(self.prefix, spec, "q8_0", weights=False)
        install(self.prefix, spec, "fp16")
        status = {entry["id"]: entry for entry in model_registry.status(self.prefix)}
        self.assertIn("granite_h_kernels.metallib",
                      status["mamba-codestral-7b-q4_k_m"]["missing"])
        self.assertIn("granite_h_weights_aot.bin",
                      status["mamba-codestral-7b-q8_0"]["missing"])
        self.assertTrue(status["mamba-codestral-7b-fp16"]["installed"])
        self.assertEqual(list(model_registry.discover(self.prefix)),
                         ["mamba-codestral-7b-fp16"])

    def test_rwkv_uses_external_weights_and_tokenizer(self):
        spec = spec_for("rwkv7-1.5b-20260805")
        install(self.prefix, spec, "fp16")
        config = model_registry.discover(self.prefix)["rwkv7-1.5b-20260805"]
        self.assertEqual(config["input_frontend"][1:], [
            "--tokenizer", "%s/models/rwkv7-1.5b-20260805/tokenizer.aot" % self.prefix])
        self.assertTrue(Path(self.prefix, "weights",
                             "rwkv7-1.5b-20260805-fp16.aot").is_file())

    def test_discovered_models_pass_the_gateway_validation(self):
        for template in ("qwen2.5-32b", "kanana-2-30b-a3b-instruct",
                         "rwkv7-1.5b-20260805", "jamba-v0.1"):
            spec = spec_for(template)
            install(self.prefix, spec, spec["precisions"][-1])
        models = model_registry.discover(self.prefix)
        self.assertEqual(len(models), 4)
        moirai_config.validate({
            "models": models,
            "session_root": self.prefix + "/session",
            "ownership_root": self.prefix + "/ownership",
        })


class CommandLineTests(unittest.TestCase):
    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_discover_prints_a_usable_configuration(self):
        with tempfile.TemporaryDirectory(prefix="moirai-cli-") as prefix:
            install(prefix, spec_for("granite-4.0-h-small"), "q4_k_m")
            code, out, _ = self.run_main("--discover", "--prefix", prefix)
            self.assertEqual(code, 0)
            config = json.loads(out)
            self.assertEqual(config["default_model"], "granite-4.0-h-small-q4_k_m")
            self.assertEqual(config["session_root"], prefix + "/session")
            self.assertEqual(config["reply_timeout"], 10)
            moirai_config.validate(config)

    def test_discover_fails_when_nothing_is_installed(self):
        with tempfile.TemporaryDirectory(prefix="moirai-cli-") as prefix:
            code, out, err = self.run_main("--discover", "--prefix", prefix)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("no installed models", err)

    def test_list_models_reports_every_model_and_its_gaps(self):
        with tempfile.TemporaryDirectory(prefix="moirai-cli-") as prefix:
            install(prefix, spec_for("zamba2-7b-instruct"), "fp16")
            code, out, err = self.run_main("--list-models", "--prefix", prefix)
            self.assertEqual(code, 0)
            count = sum(len(spec["precisions"]) for spec in model_registry.MODELS)
            self.assertIn("1 of %d models installed" % count, err)
            lines = {line.split()[0]: line for line in out.splitlines()}
            self.assertIn("installed", lines["zamba2-7b-instruct-fp16"])
            self.assertIn("missing", lines["zamba2-7b-instruct-q8_0"])
            self.assertIn("client_tools", lines["granite-4.0-h-small-q4_k_m"])


class CapabilityTests(unittest.TestCase):
    def test_capabilities_match_the_supported_features(self):
        self.assertEqual(capabilities("granite-4.0-h-small"), {
            "client_tools": True, "mcp_orchestration": True,
            "history_memory": True, "compaction": True, "reasoning_control": False, "vision": False})
        self.assertEqual(capabilities("rwkv7-1.5b-20260805"), {
            "client_tools": True, "mcp_orchestration": True,
            "history_memory": False, "compaction": False, "reasoning_control": False, "vision": False})
        self.assertEqual(capabilities("qwen2.5-32b"), {
            "client_tools": False, "mcp_orchestration": False,
            "history_memory": False, "compaction": True, "reasoning_control": False, "vision": False})
        self.assertEqual(capabilities("muse-glimmer-1.5-30b"), {
            "client_tools": True, "mcp_orchestration": True,
            "history_memory": False, "compaction": True,
            "reasoning_control": False, "vision": True})
        self.assertEqual(capabilities("qwen3.8-27b"), {
            "client_tools": True, "mcp_orchestration": True,
            "history_memory": True, "compaction": True, "reasoning_control": True, "vision": True})
        self.assertEqual(capabilities("qwen3.8-27b-512k"), capabilities("qwen3.8-27b"))
        self.assertEqual(capabilities("qwen3.5-27b"), capabilities("qwen3.8-27b"))
        self.assertEqual(capabilities("granite-4.2-30b-512k"), {
            "client_tools": True, "mcp_orchestration": True,
            "history_memory": True, "compaction": True,
            "reasoning_control": True, "vision": False})
        self.assertEqual(capabilities("granite-4.2-30b-512k-kivi8-g128"),
                         capabilities("granite-4.2-30b-512k"))
        self.assertFalse(any(capabilities("not-a-template").values()))

    def test_compaction_covers_the_hybrids_that_have_a_chat_template(self):
        # Zamba2 renders a system message like ChatML; Jamba is a base model with no turns,
        # and Mamba-Codestral's template folds a system message into the user turn.
        self.assertTrue(capabilities("zamba2-7b-instruct")["compaction"])
        self.assertFalse(capabilities("jamba-v0.1")["compaction"])
        self.assertFalse(capabilities("mamba-codestral-7b")["compaction"])
        self.assertTrue(capabilities("granite-4.2-30b-512k")["compaction"])

    def test_only_these_templates_offer_client_tools(self):
        enabled = sorted(template for template in CATALOG
                         if capabilities(template)["client_tools"])
        self.assertEqual(enabled, [
            "granite-4.0-h-small", "granite-4.2-30b", "granite-4.2-30b-512k",
            "granite-4.2-30b-512k-kivi8-g128",
            "granite-4.2-8b", "granite-4.2-8b-transmla",
            "muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-kivi8-g128",
            "muse-glimmer-1.5-30b-w4a8", "qwen3.5-27b",
            "qwen3.8-27b", "qwen3.8-27b-512k",
            "qwen3.8-27b-512k-kivi8-g128",
            "rwkv7-1.5b-20260805"])


if __name__ == "__main__":
    unittest.main()
