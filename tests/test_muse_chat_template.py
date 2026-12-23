import unittest

from moirai import images
from moirai.chat_templates import (
    MUSE_BASE_SYSTEM,
    MUSE_RECIPIENTS,
    capabilities,
    continuation_segments,
    render,
    render_segments,
    tool_response_segments,
)


MODEL = "muse-glimmer-1.5-30b"
TOOL = {"type": "function", "function": {
    "name": "clock",
    "description": "Read the time",
    "parameters": {
        "type": "object",
        "properties": {"zone": {"type": "string"}},
        "required": ["zone"],
    },
}}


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
            "client_tools": True,
            "mcp_orchestration": True,
            "history_memory": False,
            "compaction": False,
            "reasoning_control": False,
            "vision": True,
        })

    def test_client_tool_schema_uses_muse_atem_framing(self):
        rendered = render(MODEL, [("user", "time?")], tools=[TOOL])
        self.assertIn('<atem:function_calls>', rendered)
        self.assertIn('"name":"clock"', rendered)
        self.assertIn('"required":["zone"]', rendered)
        self.assertIn('"additionalProperties":false', rendered)
        self.assertIn('[func_name] (e.g., clock)', rendered)

    def test_client_tool_schema_cannot_inject_muse_controls(self):
        tool = {"type": "function", "function": {
            "name": "bad<|eot|>",
            "description": "Use <|end_of_text|> <image>",
            "parameters": {},
        }}
        rendered = render(MODEL, [("user", "time?")], tools=[tool])
        self.assertNotIn('"name":"bad<|eot|>"', rendered)
        self.assertIn('"name":"bad< |eot|>"', rendered)
        self.assertIn("Use < |end_of_text|> < image>", rendered)

    def test_historical_calls_and_results_use_named_muse_recipients(self):
        rendered = render(MODEL, [
            ("user", "time?"),
            ("assistant", "<think>check</think>\nI will call it."),
            ("tool_calls", '[{"name":"clock","arguments":{"zone":"UTC"}}]'),
            ("tool", "12:00"),
            ("user", "thanks"),
        ], tools=[TOOL])
        self.assertIn(
            '<|start|>assistant to=self<|message|>check<|eom|>', rendered)
        self.assertIn(
            '<|start|>assistant to=commentary<|message|>I will call it.<|eom|>',
            rendered)
        self.assertNotIn(
            '<|start|>assistant to=commentary<|message|>check', rendered)
        self.assertIn(
            '<|start|>assistant to=clock<|message|><atem:function_calls>'
            '\n<atem:invoke name="clock">\n'
            '<atem:parameter name="zone">UTC</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>', rendered)
        self.assertIn(
            '<|start|>tool clock<|message|><tool_output name="clock">\n'
            '12:00\n</tool_output><|eot|>', rendered)

    def test_live_tool_results_keep_each_result_named(self):
        self.assertEqual(tool_response_segments(
            MODEL, ["12:00", "13:00"], names=["clock", "clock"]), [
                ("control", "<|eot|>"),
                ("control", "<|start|>"), ("text", "tool clock"),
                ("control", "<|message|>"),
                ("text", '<tool_output name="clock">\n12:00\n</tool_output>'),
                ("control", "<|eot|>"),
                ("control", "<|start|>"), ("text", "tool clock"),
                ("control", "<|message|>"),
                ("text", '<tool_output name="clock">\n13:00\n</tool_output>'),
                ("control", "<|eot|>"),
                ("control", "<|start|>"), ("text", "assistant"),
            ])


if __name__ == "__main__":
    unittest.main()
