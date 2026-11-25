import unittest

from moirai.pressure import should_suspend, validate_config


class PressurePolicyTests(unittest.TestCase):
    def test_configuration_is_strict(self):
        validate_config(None)
        validate_config({})
        for config in (
                {"unknown": 1},
                {"min_tool_seconds": 0},
                {"warn_free_percent": 0},
                {"warn_free_percent": 10, "critical_free_percent": 10}):
            with self.assertRaises(ValueError):
                validate_config(config)

    def test_policy_requires_pressure_duration_and_resumability(self):
        warning = {"level": "warning", "free_percent": 10}
        self.assertTrue(should_suspend(warning, 10, True))
        self.assertFalse(should_suspend(warning, 9, True))
        self.assertFalse(should_suspend(warning, 10, False))
        self.assertFalse(should_suspend({"level": "normal"}, 10, True))
        self.assertTrue(should_suspend(
            {"level": "warning"}, 20, True, {"min_tool_seconds": 20}))


if __name__ == "__main__":
    unittest.main()
