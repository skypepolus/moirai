import os
import tempfile
import unittest
from unittest import mock

from moirai import model_registry, paths
from moirai.coordinator import Coordinator


def environment(**values):
    """The process environment without MOIRAE_PATH, MOIRAI_PATH and MYTH_OF_ER_HOME, then with `values`."""
    cleaned = {k: v for k, v in os.environ.items() if k not in ("MOIRAE_PATH", "MOIRAI_PATH", "MYTH_OF_ER_HOME")}
    cleaned.update(values)
    return mock.patch.dict(os.environ, cleaned, clear=True)


class PathTests(unittest.TestCase):
    def test_the_trees_default_to_the_home_directory(self):
        with environment():
            self.assertEqual(paths.moirae_path(), os.path.expanduser("~/.moirae"))
            self.assertEqual(paths.moirai_path(), os.path.expanduser("~/.moirai"))
            self.assertEqual(paths.engine_session_root(), os.path.expanduser("~/.moirae/session"))
            self.assertEqual(paths.ownership_session_root(), os.path.expanduser("~/.moirai/session"))
        with environment(MOIRAE_PATH="", MOIRAI_PATH=""):
            self.assertEqual(paths.moirae_path(), os.path.expanduser("~/.moirae"))
            self.assertEqual(paths.moirai_path(), os.path.expanduser("~/.moirai"))

    def test_the_variables_move_the_trees_independently(self):
        with environment(MOIRAE_PATH="/tmp/sandbox/moirae//"):
            self.assertEqual(paths.moirae_path(), "/tmp/sandbox/moirae")
            self.assertEqual(paths.engine_session_root(), "/tmp/sandbox/moirae/session")
            self.assertEqual(paths.moirai_path(), os.path.expanduser("~/.moirai"))
        with environment(MOIRAI_PATH="/tmp/sandbox/moirai"):
            self.assertEqual(paths.ownership_session_root(), "/tmp/sandbox/moirai/session")
            self.assertEqual(paths.engine_session_root(), os.path.expanduser("~/.moirae/session"))

    def test_a_relative_path_is_an_error_and_not_the_default(self):
        for variable, function in (("MOIRAE_PATH", paths.moirae_path), ("MOIRAI_PATH", paths.moirai_path)):
            with environment(**{variable: "sandbox"}):
                with self.assertRaisesRegex(ValueError, variable + " must be an absolute path"):
                    function()

    def test_the_suite_home_stands_in_for_the_home_directory(self):
        with environment(MYTH_OF_ER_HOME="/tmp/er//"):
            self.assertEqual(paths.suite_home(), "/tmp/er")
            self.assertEqual(paths.moirae_path(), "/tmp/er/.moirae")
            self.assertEqual(paths.moirai_path(), "/tmp/er/.moirai")
            self.assertEqual(paths.engine_session_root(), "/tmp/er/.moirae/session")
            self.assertEqual(paths.ownership_session_root(), "/tmp/er/.moirai/session")
            self.assertEqual(model_registry.default_prefix(), "/tmp/er/.moirae", "absolute, so a configuration follows it")
        with environment(MYTH_OF_ER_HOME="/tmp/er", MOIRAE_PATH="/tmp/sandbox/moirae"):
            self.assertEqual(paths.moirae_path(), "/tmp/sandbox/moirae", "the specific variable wins")
            self.assertEqual(paths.moirai_path(), "/tmp/er/.moirai")
        with environment(MYTH_OF_ER_HOME=""):
            self.assertIsNone(paths.suite_home())
            self.assertEqual(paths.moirae_path(), os.path.expanduser("~/.moirae"))
            self.assertEqual(model_registry.default_prefix(), "~/.moirae")

    def test_a_relative_suite_home_is_an_error_and_not_the_default(self):
        with environment(MYTH_OF_ER_HOME="er"):
            for function in (paths.suite_home, paths.moirae_path, paths.moirai_path, paths.engine_session_root):
                with self.assertRaisesRegex(ValueError, "MYTH_OF_ER_HOME must be an absolute path"):
                    function()

    def test_the_suites_trees_in_a_path_or_a_configuration_follow_the_suite_home(self):
        home = os.path.expanduser("~")
        with environment():
            self.assertEqual(paths.expand("~/.moirae/bin/x"), os.path.join(home, ".moirae/bin/x"))
            config = {"models": {"m": {"backend": "~/.moirae/bin/b", "args": ["~/.moirai/x", 3, None]}}}
            self.assertEqual(paths.expand_config(config), config, "unchanged without the suite home")
        with environment(MYTH_OF_ER_HOME="/tmp/er"):
            for tree in (".moirae", ".moirai", ".ananke"):
                self.assertEqual(paths.expand("~/%s" % tree), "/tmp/er/%s" % tree)
                self.assertEqual(paths.expand("~/%s/a/b" % tree), "/tmp/er/%s/a/b" % tree)
            self.assertEqual(paths.expand("~/.moiraeX/b"), os.path.join(home, ".moiraeX/b"), "only the trees")
            self.assertEqual(paths.expand("~/projects/x"), os.path.join(home, "projects/x"), "another ~ is the real home")
            self.assertEqual(paths.expand("/abs/.moirae"), "/abs/.moirae")
            self.assertEqual(paths.expand_config(config), {"models": {"m": {
                "backend": "/tmp/er/.moirae/bin/b", "args": ["/tmp/er/.moirai/x", 3, None]}}})
            self.assertEqual(paths.expand_config({"workspace": "~/projects/x"}), {"workspace": "~/projects/x"})

    def test_a_coordinator_without_roots_uses_the_trees(self):
        with environment(MOIRAE_PATH="/tmp/sandbox/moirae", MOIRAI_PATH="/tmp/sandbox/moirai"):
            coordinator = Coordinator({"model": {}})
            self.assertEqual(coordinator.session_root, "/tmp/sandbox/moirae/session")
            self.assertEqual(coordinator.ownership_root, "/tmp/sandbox/moirai/session")
            explicit = Coordinator({"model": {}}, session_root="/elsewhere/engine", ownership_root="/elsewhere/own")
            self.assertEqual((explicit.session_root, explicit.ownership_root), ("/elsewhere/engine", "/elsewhere/own"))

    def test_discovery_looks_under_moirae_path(self):
        with environment():
            self.assertEqual(model_registry.default_prefix(), "~/.moirae")
        with tempfile.TemporaryDirectory() as directory, environment(MOIRAE_PATH=directory):
            self.assertEqual(model_registry.default_prefix(), directory)
            self.assertEqual(model_registry.discover(), {})
            self.assertTrue(all(entry["missing"] for entry in model_registry.status()))
            config = model_registry.model_config(model_registry.MODELS[0], "fp16")
            self.assertTrue(config["backend"].startswith(directory + "/bin/"))


if __name__ == "__main__":
    unittest.main()
