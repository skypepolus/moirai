import unittest
from unittest import mock

from moirai.pressure import should_suspend, validate_config
from moirai.coordinator import Coordinator, EngineError


class PressurePolicyTests(unittest.TestCase):
    def test_configuration_is_strict(self):
        validate_config(None)
        validate_config({})
        validate_config({"client_tool_idle_seconds": 90})
        validate_config({"client_tool_stop_on_call": True})
        for config in (
                {"unknown": 1},
                {"client_tool_idle_seconds": 0},
                {"client_tool_idle_seconds": "90"},
                {"client_tool_stop_on_call": 1},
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

    def test_session_suspends_only_when_policy_and_pressure_qualify(self):
        coordinator = Coordinator({})
        session = mock.Mock(model="model", id="1234567890ABCDEF")
        coordinator.models["model"] = {"pressure_suspend": {
            "min_tool_seconds": 10, "estimated_tool_seconds": 10}}
        coordinator._session = session
        session.close.return_value = True
        with mock.patch("moirai.coordinator.resources.system_memory",
                        return_value={"level": "warning"}):
            self.assertEqual(coordinator._suspend_for_memory_pressure(session),
                             (session, True))
        self.assertIsNone(coordinator._session)
        session.close.return_value = False
        coordinator._session = session
        with mock.patch("moirai.coordinator.resources.system_memory",
                        return_value={"level": "critical"}):
            with self.assertRaisesRegex(EngineError, "did not suspend cleanly"):
                coordinator._suspend_for_memory_pressure(session)

    def test_client_only_fields_do_not_enable_internal_tool_pressure_suspend(self):
        coordinator = Coordinator({})
        session = mock.Mock(model="model")
        coordinator.models["model"] = {"pressure_suspend": {
            "client_tool_idle_seconds": 60,
            "client_tool_stop_on_call": True,
        }}
        with mock.patch("moirai.coordinator.resources.system_memory",
                        return_value={"level": "critical", "free_percent": 1}):
            self.assertEqual(coordinator._suspend_for_memory_pressure(session),
                             (session, False))

    def test_resume_requires_the_same_engine_session(self):
        coordinator = Coordinator({})
        old = mock.Mock(model="model", id="1234567890ABCDEF")
        replacement = mock.Mock(id="ABCDEF1234567890")
        with mock.patch.object(coordinator, "_start_link",
                               side_effect=lambda _model:
                               setattr(coordinator, "_session", replacement)):
            with self.assertRaisesRegex(EngineError, "same engine session"):
                coordinator._resume_after_memory_pressure(old)
        replacement.id = old.id
        with mock.patch.object(coordinator, "_start_link",
                               side_effect=lambda _model:
                               setattr(coordinator, "_session", replacement)):
            self.assertIs(coordinator._resume_after_memory_pressure(old), replacement)
        self.assertTrue(replacement.healthy)


if __name__ == "__main__":
    unittest.main()
