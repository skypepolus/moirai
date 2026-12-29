"""The Gemma 4 chat template: the Python catalog renderer and the C
frontends' MOIRAE_CHAT_TEMPLATE_GEMMA macro must produce the same
prompt for a single user message.

Canonical Gemma 4 (thinking off, no system/tools):
  <bos><|turn>user\n{content}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>
"""
import codecs
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from moirai.chat_templates import CATALOG, render_segments  # noqa: E402

TEXT = "What is 2 plus 2?"

EXPECTED_SEGMENTS = [
    ("control", "<bos>"),
    ("control", "<|turn>"),
    ("text", f"user\n{TEXT}"),
    ("control", "<turn|>"),
    ("text", "\n"),
    ("control", "<|turn>"),
    ("text", "model\n"),
    ("control", "<|channel>"),
    ("text", "thought\n"),
    ("control", "<channel|>"),
]


def _macro_literals(header_path):
    """The string literals of the MOIRAE_CHAT_TEMPLATE_GEMMA macro."""
    with open(header_path, encoding="utf-8") as handle:
        lines = handle.readlines()
    start = next((i for i, line in enumerate(lines)
                  if line.startswith("#define MOIRAE_CHAT_TEMPLATE_GEMMA")), None)
    if start is None:
        raise AssertionError("MOIRAE_CHAT_TEMPLATE_GEMMA not found in header")
    literals = []
    for line in lines[start:]:
        body = line.strip()
        if body.endswith("\\"):
            body = body[:-1]
        # Scan one literal at a time, honouring backslash escapes.
        i = 0
        while i < len(body):
            if body[i] != '"':
                i += 1
                continue
            i += 1
            token = ""
            while i < len(body) and body[i] != '"':
                if body[i] == "\\" and i + 1 < len(body):
                    token += body[i:i + 2]
                    i += 2
                else:
                    token += body[i]
                    i += 1
            i += 1  # closing quote
            literals.append(token)
        if not line.rstrip().endswith("\\"):
            break
    return literals


def _macro_segments(header_path):
    """Decode the MOIRAE_CHAT_TEMPLATE_GEMMA macro into segments.

    GS (\x1D) opens a control segment, RS (\x1E) a text segment, SUB
    (\x1A) closes one; %s is the user text placeholder.
    """
    decoded = codecs.decode("".join(_macro_literals(header_path)),
                            "unicode_escape").replace("%s", TEXT)
    segments = []
    state = None
    buf = ""
    for ch in decoded:
        code = ord(ch)
        if code == 0x1D:
            if buf:
                segments.append(("text", buf))
            state, buf = "control", ""
        elif code == 0x1E:
            if buf:
                segments.append(("text", buf))
            state, buf = "text", ""
        elif code == 0x1A:
            if buf:
                segments.append((state, buf))
            state, buf = None, ""
        elif code in (0x02, 0x03):
            continue  # initial state marker / end marker
        else:
            buf += ch
    if buf:
        segments.append((state, buf))
    return segments


class GemmaChatTemplateTests(unittest.TestCase):
    def test_catalog_entry(self):
        self.assertEqual(CATALOG["gemma-4-31b"],
                         {"style": "gemma", "default_system": None, "thinking": False})

    def test_python_renderer(self):
        self.assertEqual(render_segments("gemma-4-31b", [("user", TEXT)]),
                         EXPECTED_SEGMENTS)

    def test_system_message_becomes_system_turn(self):
        segments = render_segments(
            "gemma-4-31b", [("system", "Be brief."), ("user", TEXT)])
        self.assertEqual(segments[:3], [
            ("control", "<bos>"), ("control", "<|turn>"), ("text", "system\nBe brief.")])
        self.assertEqual(segments[3], ("control", "<turn|>"))

    def test_c_macro_matches_python_renderer(self):
        header = os.path.join(ROOT, "..", "ananke", "include", "moirae_chat_templates.h")
        self.assertEqual(_macro_segments(header), EXPECTED_SEGMENTS)


if __name__ == "__main__":
    unittest.main()