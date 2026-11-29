import os
import tempfile
import unittest
from unittest import mock

from moirai import model_registry, paths
from moirai.coordinator import Coordinator


def environment(**values):
    """The process environment without MOIRAE_PATH and MOIRAI_PATH, then with `values`."""
    cleaned = {k: v for k, v in os.environ.items() if k not in ("MOIRAE_PATH", "MOIRAI_PATH")}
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
