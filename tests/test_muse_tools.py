"""Muse Glimmer ATEM client-tool parsing."""
import unittest

from moirai import mcp_orchestration as orchestration


SCHEMAS = {
    "read_file": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "options": {"type": "object"},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    "read&file": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    },
    "none": None,
}
OPEN = ("control", "<tool_call>")
CLOSE = ("control", "</tool_call>")


def call(name, parameters=""):
    body = (
        "<atem:function_calls>\n<atem:invoke name=\"%s\">\n%s"
        "</atem:invoke>\n</atem:function_calls>" % (name, parameters))
    return [OPEN, ("text", body), CLOSE]


def parameter(name, value):
    return '<atem:parameter name="%s">%s</atem:parameter>\n' % (name, value)


class MuseToolParsingTests(unittest.TestCase):
    def parse(self, events):
        return orchestration.parse_muse_calls(events, SCHEMAS, client_owned=True)

    def test_typed_values_and_multiple_calls_are_preserved(self):
        events = [
            ("text", "I will read it."),
            *call("read_file", parameter("path", " README.md ") +
                  parameter("start_line", "3") + parameter("options", '{"raw":true}')),
            *call("none"),
            ("text", "\n"),
        ]
        self.assertEqual(self.parse(events), [
            ("read_file", {
                "path": " README.md ", "start_line": 3, "options": {"raw": True},
            }),
            ("none", {}),
        ])

    def test_attribute_entities_are_decoded(self):
        self.assertEqual(
            self.parse(call("read&amp;file", parameter("path", "x"))),
            [("read&file", {"path": "x"})],
        )

    def test_malformed_calls_are_rejected(self):
        invalid = {
            "unknown": call("other"),
            "missing required": call("read_file"),
            "unknown parameter": call("read_file", parameter("other", "x")),
            "parameter on empty schema": call("none", parameter("other", "x")),
            "duplicate parameter": call(
                "read_file", parameter("path", "x") + parameter("path", "y")),
            "two invocations": [OPEN, ("text",
                "<atem:function_calls><atem:invoke name=\"none\"></atem:invoke>"
                "<atem:invoke name=\"none\"></atem:invoke></atem:function_calls>"), CLOSE],
            "trailing words": call("none") + [("text", "done")],
            "unclosed": [OPEN, ("text", "<atem:function_calls>"), CLOSE],
            "too long": call("read_file", parameter("path", "x" * 20000)),
            "bad entity": call("read&bogus;file"),
        }
        for name, events in invalid.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.parse(events)


if __name__ == "__main__":
    unittest.main()
