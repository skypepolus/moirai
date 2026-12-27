import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai import config as gateway_config  # noqa: E402
from moirai import settings  # noqa: E402

ENGINE = {role: "/bin/echo" for role in ("session_create", "backend", "input_frontend", "output_frontend",
                                         "shutdown")}


def models(*names):
    return {name: dict(ENGINE) for name in names}


class BuiltinMcpTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(os.path.realpath(self.temporary.name))
        (self.root / "bin").mkdir()
        for name in settings.BUILTIN:
            program = self.root / "bin" / ("moirai-" + name)
            program.write_text("#!/bin/sh\n")
            program.chmod(0o755)
        self.environment = {"MOIRAI_PATH": str(self.root)}
        patcher = mock.patch.dict(os.environ, self.environment)
        patcher.start()
        self.addCleanup(patcher.stop)

    def apply(self, enabled, config):
        with mock.patch.dict(os.environ, {"MOIRAI_BUILTIN_MCP": enabled}):
            return settings.apply_builtin_mcp(config)

    def test_unset_leaves_the_configuration_alone(self):
        config = {"models": models("granite-4.0-h-small"), "mcp_servers": {"mine": {"command": "/bin/echo"}}}
        before = json.dumps(config, sort_keys=True)
        os.environ.pop("MOIRAI_BUILTIN_MCP", None)
        self.assertIsNone(settings.enabled_builtins())
        self.assertEqual(json.dumps(settings.apply_builtin_mcp(config), sort_keys=True), before)

    def test_list_parsing(self):
        for value, expected in (("", []), (" timers , clock,,", ["clock", "timers"]), ("reflection,clock,clock",
                                                                                      ["clock", "reflection"])):
            with mock.patch.dict(os.environ, {"MOIRAI_BUILTIN_MCP": value}):
                self.assertEqual(settings.enabled_builtins(), expected)
        with mock.patch.dict(os.environ, {"MOIRAI_BUILTIN_MCP": "clock,weather"}):
            with self.assertRaisesRegex(ValueError, "weather"):
                settings.enabled_builtins()

    def test_servers_orchestration_and_wakeups_are_added(self):
        config = self.apply("clock,timers,reflection", {"models": models("granite-4.0-h-small", "qwen2.5-32b")})
        servers = config["mcp_servers"]
        self.assertEqual(servers["clock"]["command"], str(self.root / "bin" / "moirai-clock"))
        self.assertEqual(servers["timers"]["allowed_tools"], ["timer", "alarm"])
        self.assertEqual(servers["reflection"]["args"],
                         ["--state-file", str(self.root / "reflection" / "scratchpad.json")])
        self.assertEqual(config["models"]["granite-4.0-h-small"]["mcp_orchestration"],
                         {"max_rounds": 4, "tools": ["clock/clock", "timers/timer", "timers/alarm",
                                                     "reflection/reflection_scratchpad"]})
        self.assertNotIn("mcp_orchestration", config["models"]["qwen2.5-32b"])    # it cannot orchestrate
        self.assertEqual(config["wakeups"], {"server": "timers", "max_per_day": 20})

    def test_exactly_the_listed_servers_stay_on(self):
        config = {"models": models("granite-4.0-h-small"),
                  "mcp_servers": {"clock": {"command": "/bin/echo"}, "mine": {"command": "/bin/echo",
                                                                               "allowed_tools": ["x"]},
                                  "timers": {"command": "/bin/echo"}},
                  "wakeups": {"server": "timers", "max_per_day": 5}}
        config["models"]["granite-4.0-h-small"]["mcp_orchestration"] = {
            "tools": ["mine/x", "timers/timer", "clock/clock"], "max_rounds": 2}
        result = self.apply("clock", config)
        self.assertEqual(sorted(result["mcp_servers"]), ["clock", "mine"])
        self.assertEqual(result["mcp_servers"]["clock"]["command"], str(self.root / "bin" / "moirai-clock"))
        self.assertEqual(result["models"]["granite-4.0-h-small"]["mcp_orchestration"],
                         {"tools": ["mine/x", "clock/clock"], "max_rounds": 2})
        self.assertNotIn("wakeups", result)

    def test_turning_everything_off_removes_what_only_they_offered(self):
        on = self.apply("clock,timers", {"models": models("granite-4.0-h-small")})
        off = self.apply("", json.loads(json.dumps(on)))
        self.assertEqual(off["mcp_servers"], {})
        self.assertNotIn("mcp_orchestration", off["models"]["granite-4.0-h-small"])
        self.assertNotIn("wakeups", off)

    def test_a_missing_program_is_refused(self):
        (self.root / "bin" / "moirai-timers").unlink()
        with self.assertRaisesRegex(ValueError, "timers is not installed"):
            self.apply("timers", {"models": models("granite-4.0-h-small")})

    def test_the_result_passes_the_gateways_validation(self):
        path = self.root / "config.json"
        path.write_text(json.dumps({"models": models("granite-4.0-h-small"),
                                    "session_root": str(self.root / "engines"),
                                    "ownership_root": str(self.root / "sessions")}))
        with mock.patch.dict(os.environ, {"MOIRAI_BUILTIN_MCP": "clock,timers,reflection"}):
            config = gateway_config.load(str(path))
        self.assertEqual(config["wakeups"]["server"], "timers")
        self.assertEqual(len(config["models"]["granite-4.0-h-small"]["mcp_orchestration"]["tools"]), 4)


if __name__ == "__main__":
    unittest.main()
