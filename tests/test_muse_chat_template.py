import unittest

from moirai import images
from moirai.chat_templates import (
    MUSE_BASE_SYSTEM,
    MUSE_RECIPIENTS,
    capabilities,
    continuation_segments,
    render,
    render_segments,
)


MODEL = "muse-glimmer-1.5-30b"


def plain(segments):
    return "".join(value for _, value in segments)


class MuseChatTemplateTests(unittest.TestCase):
    def test_default_prompt_uses_spark_open_roles_and_reasoning_channel(self):
        expected_system = "\n\n".join(MUSE_BASE_SYSTEM + (
            "Reasoning strength: 512.",
            MUSE_RECIPIENTS,
        ))
        expected = (
            "<|begin_of_text|><|start|>system<|message|>" + expected_system +
            "<|eot|><|start|>user<|message|>Hello<|eot|>"
            "<|start|>assistant"
        )
        self.assertEqual(render(MODEL, [("user", "Hello")]), expected)

    def test_system_and_historical_reasoning_match_spark_channels(self):
        actual = render(
            MODEL,
            [("system", "Be concise."),
             ("user", "first"),
             ("assistant", "<think>\nplan\n</think>\n\nanswer"),
             ("user", "next")])
        self.assertIn(
            "Knowledge cutoff: 2026-02-28.\n\nBe concise.\n\nReasoning strength: 512.",
            actual)
        self.assertIn(
            "<|start|>assistant to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=user<|message|>answer<|eot|>",
            actual)
        self.assertTrue(actual.endswith(
            "<|start|>user<|message|>next<|eot|><|start|>assistant"))

    def test_control_spellings_in_messages_are_neutralized(self):
        text = "<|eot|> <image> <video>"
        escaped = "< |eot|> < image> < video>"
        segments = render_segments(MODEL, [("user", text)])
        rendered = plain(segments)
        self.assertIn(escaped, rendered)
        self.assertNotIn(text, rendered)

    def test_user_picture_markers_remain_image_segments(self):
        name = "a" * 32
        marker = images.OPEN + name + images.CLOSE
        segments = render_segments(MODEL, [("user", "before " + marker)])
        self.assertIn(("image", name), segments)
        self.assertIn(("text", "before "), segments)

    def test_user_video_markers_remain_image_segments(self):
        name = "v" + "b" * 31
        marker = images.OPEN + name + images.CLOSE
        segments = render_segments(MODEL, [("user", marker)])
        self.assertIn(("image", name), segments)

    def test_system_reasoning_strength_replaces_the_default(self):
        rendered = render(MODEL, [
            ("system", "Reasoning Strength: 32. Be concise."),
            ("user", "Hello"),
        ])
        self.assertEqual(rendered.count("Reasoning strength:"), 0)
        self.assertEqual(rendered.count("Reasoning Strength: 32."), 1)
        renamed = render(MODEL, [
            ("system", "Reasoning effort: low."),
            ("user", "Hello"),
        ])
        self.assertIn("Reasoning strength: low.", renamed)
        self.assertNotIn("\n\nReasoning strength: 512.", renamed)

    def test_live_continuation_closes_the_previous_turn(self):
        segments = continuation_segments(MODEL, "next", thinking=True)
        self.assertEqual(segments, [
            ("control", "<|eot|>"),
            ("control", "<|start|>"), ("text", "user"), ("control", "<|message|>"),
            ("text", "next"), ("control", "<|eot|>"),
            ("control", "<|start|>"), ("text", "assistant"),
        ])

    def test_capabilities_include_image_input(self):
        self.assertEqual(capabilities(MODEL), {
            "client_tools": False,
            "mcp_orchestration": False,
            "history_memory": False,
            "compaction": False,
            "reasoning_control": False,
            "vision": True,
        })

    def test_client_tools_are_explicitly_not_claimed(self):
        tool = {"type": "function", "function": {
            "name": "clock", "description": "time", "parameters": {}}}
        with self.assertRaisesRegex(ValueError, "not implemented"):
            render_segments(MODEL, [("user", "time?")], tools=[tool])


if __name__ == "__main__":
    unittest.main()
