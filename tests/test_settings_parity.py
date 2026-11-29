"""The Python and C gateways apply MOIRAI_BUILTIN_MCP identically (moirai/settings.py, src/settings.c)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "moirai"

ENGINE = {role: "/bin/echo" for role in ("session_create", "backend", "input_frontend", "output_frontend",
                                         "shutdown")}


def model(template, **extra):
    return dict(ENGINE, chat_template=template, **extra)


CONFIGS = {
    "plain": {"models": {"granite-4.0-h-small": model("granite-4.0-h-small"),
                         "qwen2.5-32b": model("qwen2.5-32b"),
                         "rwkv": model("rwkv7-1.5b-20260805")}},
    "own servers": {
        "models": {"granite-4.0-h-small": model("granite-4.0-h-small", mcp_orchestration={
            "tools": ["mine/x", "clock/clock", "reflection/reflection_scratchpad"], "max_rounds": 2})},
        "mcp_servers": {"mine": {"command": "/bin/echo", "allowed_tools": ["x"]},
                        "clock": {"command": "/bin/echo", "allowed_tools": ["clock"]}},
        "wakeups": {"server": "timers", "max_per_day": 5}},
    "own wakeups": {"models": {"granite-4.0-h-small": model("granite-4.0-h-small")},
                    "mcp_servers": {"mine": {"command": "/bin/echo"}}, "wakeups": {"server": "mine"}},
    "other settings": {"models": {"granite-4.0-h-small": model("granite-4.0-h-small")},
                       "host": "127.0.0.1", "port": 8080, "queue_limit": 3, "default_model": "granite-4.0-h-small"},
}
SELECTIONS = ("", "clock", "reflection", "clock,reflection", " reflection , clock ,", "reflection,reflection")


@unittest.skipUnless(BINARY.exists(), "build/moirai is not built")
class BuiltinMcpParity(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(os.path.realpath(self.temporary.name))
        (self.root / "bin").mkdir()
        for name in ("clock", "timers", "reflection"):
            program = self.root / "bin" / ("moirai-" + name)
            program.write_text("#!/bin/sh\n")
            program.chmod(0o755)

    def run_both(self, config, selection, moirai_path=None):
        path = self.root / "config.json"
        path.write_text(json.dumps(config))
        env = dict(os.environ, MOIRAI_PATH=moirai_path or str(self.root), MOIRAI_BUILTIN_MCP=selection,
                   ANANKE_CHAT_TEMPLATES=str(ROOT.parent / "ananke" / "chat_templates.json"))
        results = []
        for command in ([sys.executable, "-m", "moirai"], [str(BINARY)]):
            done = subprocess.run(command + ["--config", str(path), "--print-config"], cwd=ROOT, env=env,
                                  capture_output=True, text=True)
            results.append(done)
        return results

    def test_the_same_configuration_comes_out(self):
        for name, config in CONFIGS.items():
            for selection in SELECTIONS:
                with self.subTest(config=name, selection=selection):
                    python, native = self.run_both(config, selection)
                    self.assertEqual((python.returncode, native.returncode), (0, 0), python.stderr + native.stderr)
                    self.assertEqual(json.loads(python.stdout), json.loads(native.stdout))

    def test_unset_changes_nothing(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(CONFIGS["own servers"]))
        env = {key: value for key, value in os.environ.items() if key != "MOIRAI_BUILTIN_MCP"}
        out = [subprocess.run(command + ["--config", str(path), "--print-config"], cwd=ROOT, env=env,
                              capture_output=True, text=True).stdout
               for command in ([sys.executable, "-m", "moirai"], [str(BINARY)])]
        self.assertEqual(json.loads(out[0]), CONFIGS["own servers"])
        self.assertEqual(json.loads(out[1]), CONFIGS["own servers"])

    def test_both_refuse_an_unknown_name_and_a_missing_program(self):
        python, native = self.run_both(CONFIGS["plain"], "clock,weather")
        self.assertNotEqual(python.returncode, 0)
        self.assertNotEqual(native.returncode, 0)
        self.assertIn("weather", python.stderr)
        self.assertIn("weather", native.stderr)
        (self.root / "bin" / "moirai-reflection").unlink()
        python, native = self.run_both(CONFIGS["plain"], "reflection")
        self.assertNotEqual(python.returncode, 0)
        self.assertNotEqual(native.returncode, 0)
        self.assertIn("reflection is not installed", python.stderr)
        self.assertIn("reflection is not installed", native.stderr)

    def test_the_c_gateway_has_no_wakeups_for_timers(self):
        _, native = self.run_both(CONFIGS["plain"], "timers")
        self.assertNotEqual(native.returncode, 0)
        self.assertIn("wake-ups", native.stderr)


if __name__ == "__main__":
    unittest.main()
