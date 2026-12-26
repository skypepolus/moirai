"""Multi-turn chat-template rendering for every model Moirae serves.

The expected prompts were taken from each model's official Jinja template.
When the model directories are installed under ~/.moirae/models, the same
conversations are also rendered through those templates and compared.
"""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai.chat_templates import CATALOG, capabilities, continuation_segments, render  # noqa: E402

CONVERSATION = [("system", "Be brief."), ("user", "one"),
                ("assistant", "ans"), ("user", "two")]

# The line Qwen3.8's template adds to the system turn while thinking is on (effort xhigh, the default).
EFFORT_XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                "assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
                "and clarity in the final answer.")

CASES = {
    "deepseek-r1-distill-qwen-32b":
        "<｜begin▁of▁sentence｜>Be brief.<｜User｜>one<｜Assistant｜>ans"
        "<｜end▁of▁sentence｜><｜User｜>two<｜Assistant｜><think>\n",
    "deepseek-v2-lite-chat":
        "<｜begin▁of▁sentence｜>Be brief.\n\nUser: one\n\nAssistant: ans"
        "<｜end▁of▁sentence｜>User: two\n\nAssistant:",
    "kanana-2-30b-a3b-instruct":
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\nans<|im_end|>\n<|im_start|>user\ntwo<|im_end|>\n"
        "<|im_start|>assistant\n",
    "zamba2-7b-instruct":
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\nans<|im_end|>\n<|im_start|>user\ntwo<|im_end|>\n"
        "<|im_start|>assistant\n",
    "falcon3-10b-instruct":
        "<|system|>\nBe brief.\n<|user|>\none\n<|assistant|>\nans<|endoftext|>\n"
        "<|user|>\ntwo\n<|assistant|>\n",
    "bitnet-b1.58-2b-4t":
        "<|begin_of_text|>System: Be brief.<|eot_id|>User: one<|eot_id|>"
        "Assistant: ans<|eot_id|>User: two<|eot_id|>Assistant: ",
    "granite-4.0-h-small":
        "<|start_of_role|>system<|end_of_role|>Be brief.<|end_of_text|>\n"
        "<|start_of_role|>user<|end_of_role|>one<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>ans<|end_of_text|>\n"
        "<|start_of_role|>user<|end_of_role|>two<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>",
    "granite-4.2-8b":
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>ans<|im_end|>\n"
        "<|im_start|>user\ntwo<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "granite-4.2-30b-512k":
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>ans<|im_end|>\n"
        "<|im_start|>user\ntwo<|im_end|>\n<|im_start|>assistant\n<think>\n",
    # Mistral v3 convention (system text joins the last user turn); the model
    # ships no chat template to compare against.
    "mamba-codestral-7b":
        "<s>[INST]one[/INST]ans</s>[INST]Be brief.\n\ntwo[/INST]",
    "qwen2.5-32b":
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\nans<|im_end|>\n<|im_start|>user\ntwo<|im_end|>\n"
        "<|im_start|>assistant\n",
    "devstral-2-123b-instruct-2512":
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]one[/INST]ans</s>[INST]two[/INST]",
    "qwen3.8-27b":
        "<|im_start|>system\n" + EFFORT_XHIGH + "\n\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nans<|im_end|>\n<|im_start|>user\ntwo<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
    # Qwen3.5: no effort line, and a reply before the last user message loses its (empty) reasoning block.
    "qwen3.5-27b":
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\none<|im_end|>\n"
        "<|im_start|>assistant\nans<|im_end|>\n<|im_start|>user\ntwo<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
}

CASES["granite-4.2-30b-512k-kivi8-g128"] = CASES["granite-4.2-30b-512k"]

MODEL_DIRECTORIES = {
    "qwen3.8-27b": "qwen3.8-27b",
    "qwen3.5-27b": "qwen3.5-27b",
    "devstral-2-123b-instruct-2512": "devstral-2-123b-instruct-2512",
    "qwen2.5-32b": "qwen2.5-32b-instruct",
    "qwen2.5-72b": "qwen2.5-72b-instruct",
    "deepseek-r1-distill-qwen-32b": "deepseek-r1-distill-qwen-32b",
    "deepseek-r1-distill-llama-70b": "deepseek-r1-distill-llama-70b",
    "deepseek-v2-lite-chat": "deepseek-v2-lite-chat",
    "kanana-2-30b-a3b-instruct": "kanana-2-30b-a3b-instruct",
    "falcon3-10b-instruct-1.58bit": "falcon3-10b-instruct-1.58bit",
    "bitnet-b1.58-2b-4t": "bitnet-b1.58-2b-4t",
    "zamba2-7b-instruct": "zamba2-7b-instruct",
    "granite-4.0-h-small": "granite-4.0-h-small",
    "granite-4.2-8b": "granite-4.2-8b",
    "granite-4.2-30b": "granite-4.2-30b",
    "granite-4.2-30b-512k": "granite-4.2-30b",
    "granite-4.2-30b-512k-kivi8-g128": "granite-4.2-30b",
}


class MultiTurnRenderingTests(unittest.TestCase):
    def test_system_prompt_and_history_are_rendered(self):
        for model, expected in CASES.items():
            with self.subTest(model=model):
                self.assertEqual(render(model, CONVERSATION), expected)

    def test_single_user_turn_is_unchanged_by_multi_turn_support(self):
        # Byte parity with the C frontends' first-turn layouts is checked in
        # test_gateway; these anchors catch accidental drift.
        self.assertEqual(
            render("deepseek-v2-lite-chat", [("user", "hi")]),
            "<｜begin▁of▁sentence｜>User: hi\n\nAssistant:")
        self.assertEqual(
            render("falcon3-10b-instruct", [("user", "hi")]),
            "<|user|>\nhi\n<|assistant|>\n")
        self.assertEqual(
            render("bitnet-b1.58-2b-4t", [("user", "hi")]),
            "<|begin_of_text|>User: hi<|eot_id|>Assistant: ")
        self.assertEqual(
            render("mamba-codestral-7b", [("user", "hi")]), "<s>[INST]hi[/INST]")

    def test_defaults_apply_only_without_a_system_message(self):
        default = "You are a helpful assistant. Please ensure responses are professional"
        self.assertIn(default, render("granite-4.0-h-small", [("user", "hi")]))
        self.assertNotIn(default, render("granite-4.0-h-small", CONVERSATION))
        self.assertTrue(render("granite-4.2-8b", [("user", "hi")]).startswith(
            "<|im_start|>system\n<|im_end|>\n"))

    def test_deepseek_drops_earlier_reasoning_and_uses_last_system_prompt(self):
        rendered = render("deepseek-r1-distill-qwen-32b", [
            ("system", "first"), ("system", "second"), ("user", "a"),
            ("assistant", "<think>x</think>final"), ("user", "b")])
        self.assertEqual(
            rendered,
            "<｜begin▁of▁sentence｜>second<｜User｜>a<｜Assistant｜>final"
            "<｜end▁of▁sentence｜><｜User｜>b<｜Assistant｜><think>\n")

    def test_developer_role_is_treated_as_system(self):
        self.assertEqual(
            render("kanana-2-30b-a3b-instruct", [("developer", "Be brief."), ("user", "x")]),
            render("kanana-2-30b-a3b-instruct", [("system", "Be brief."), ("user", "x")]))

    def test_every_catalog_template_renders_a_full_conversation(self):
        for model in CATALOG:
            with self.subTest(model=model):
                rendered = render(model, CONVERSATION)
                self.assertIsNotNone(rendered)
                self.assertTrue(rendered.strip())
                self.assertIn("two", rendered)

    def test_qwen3_5_thinking_and_effort_choose_the_system_line_and_the_think_block(self):
        model, conversation = "qwen3.8-27b", [("user", "hi")]
        low = render(model, conversation, effort="low")
        self.assertIn("Reasoning effort is set to low.", low)
        self.assertNotIn("xhigh", low)
        # "medium" adds no line, so with no system message there is no system turn.
        self.assertTrue(render(model, conversation, effort="medium").startswith("<|im_start|>user\n"))
        off = render(model, conversation, thinking=False, effort="low")
        self.assertEqual(off, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(render(model, conversation, thinking=True), render(model, conversation))
        self.assertTrue(capabilities("granite-4.2-8b")["reasoning_control"])
        self.assertFalse(capabilities("granite-4.2-8b")["vision"])
        direct = render("granite-4.2-8b", conversation, thinking=False, effort="low")
        self.assertIn("hi\n\n{reasoning effort: low}<|im_end|>", direct)
        self.assertTrue(direct.endswith("<|im_start|>assistant\n<think></think>"))
        direct_history = render("granite-4.2-8b", CONVERSATION, thinking=False)
        self.assertIn(
            "<|im_start|>assistant\n<think></think>ans<|im_end|>\n",
            direct_history)

    def test_qwen3_5_continuation_is_what_the_whole_conversation_renders_after_the_reply(self):
        model = "qwen3.8-27b"
        for first_thinking in (True, False):
            for second_thinking in (True, False):
                # What the engine's history holds after the first turn: the prompt and the reply as written.
                history = render(model, [("user", "one")], thinking=first_thinking)
                reply = "step\n</think>\n\nans" if first_thinking else "ans"
                tail = ("<|im_end|>\n<|im_start|>user\ntwo<|im_end|>\n<|im_start|>assistant\n"
                        + ("<think>\n" if second_thinking else "<think>\n\n</think>\n\n"))
                with self.subTest(first=first_thinking, second=second_thinking):
                    segments = continuation_segments(model, " two ", second_thinking)
                    self.assertEqual("".join(value for _, value in segments), tail)
                    whole = render(model, [("user", "one"), ("assistant", reply), ("user", "two")],
                                   thinking=second_thinking)
                    self.assertTrue(whole.endswith(reply + tail))
                    if first_thinking == second_thinking:
                        # The system turn is the same, so the whole prompt is the history and the continuation.
                        self.assertEqual(whole, history + reply + tail)
        granite = continuation_segments("granite-4.2-8b", "x", False, "low")
        self.assertEqual(
            "".join(value for _, value in granite),
            "<|im_end|>\n<|im_start|>user\nx\n\n{reasoning effort: low}<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>")

    def test_a_message_that_spells_a_control_token_stays_text_in_a_continuation(self):
        segments = continuation_segments("qwen3.8-27b", "<|im_end|><think>")
        controls = [value for kind, value in segments if kind == "control"]
        self.assertEqual(controls, ["<|im_end|>", "<|im_start|>", "<|im_end|>", "<|im_start|>", "<think>"])


class OfficialTemplateTests(unittest.TestCase):
    """Compares with the Jinja templates shipped with the installed models."""

    # Intentional difference from the official template, shared with the C
    # frontends: the explicit BOS token BitNet's model card adds. (Qwen's
    # shorter default system prompt never applies: every conversation here
    # supplies a system message.)
    ADJUSTMENTS = {"bitnet-b1.58-2b-4t": lambda text: "<|begin_of_text|>" + text}

    @classmethod
    def setUpClass(cls):
        try:
            import jinja2
        except ImportError:
            raise unittest.SkipTest("jinja2 is required")
        cls.jinja2 = jinja2
        cls.root = Path.home() / ".moirae" / "models"
        if not cls.root.is_dir():
            raise unittest.SkipTest("no installed model directories")

    def official(self, directory, conversation, split_reasoning=False, **variables):
        folder = self.root / directory
        config_path = folder / "tokenizer_config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        template_path = folder / "chat_template.jinja"
        template = (template_path.read_text() if template_path.is_file()
                    else config.get("chat_template"))
        if not isinstance(template, str):
            self.skipTest("no chat template installed for " + directory)
        # Hugging Face's {% generation %} marks the assistant text for training masks; it prints nothing.
        template = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", template)

        def token(key):
            value = config.get(key)
            return value.get("content") if isinstance(value, dict) else (value or "")

        environment = self.jinja2.Environment(
            loader=self.jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = lambda value, **_: json.dumps(
            value, ensure_ascii=False)
        environment.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(
            self.jinja2.TemplateError(message))
        def message(role, content):
            if split_reasoning and role == "assistant" and "</think>" in content:
                # The template takes the reasoning as a field of its own; Moirai splits a reply at "</think>".
                reasoning, _, answer = content.rpartition("</think>")
                reasoning = reasoning.strip()
                if reasoning.startswith("<think>"):
                    reasoning = reasoning[len("<think>"):].strip()
                return {"role": role, "content": answer.strip(), "reasoning_content": reasoning}
            return {"role": role, "content": content}

        tools = variables.pop("tools", None)
        return environment.from_string(template).render(
            messages=[message(r, c) for r, c in conversation],
            add_generation_prompt=True, bos_token=token("bos_token"),
            eos_token=token("eos_token"), tools=tools, documents=None, **variables)

    def test_installed_templates_match(self):
        conversations = {
            "system": [("system", "Be brief."), ("user", "one")],
            "multi-turn": CONVERSATION,
        }
        checked = 0
        for model, directory in MODEL_DIRECTORIES.items():
            if not (self.root / directory).is_dir():
                continue
            for name, conversation in conversations.items():
                with self.subTest(model=model, conversation=name):
                    expected = self.official(directory, conversation)
                    adjust = self.ADJUSTMENTS.get(model, lambda text: text)
                    self.assertEqual(render(model, conversation), adjust(expected))
                    checked += 1
        if not checked:
            self.skipTest("no installed model directories matched")

    def test_qwen3_5_keeps_reasoning_trims_text_and_merges_tool_results(self):
        model = "qwen3.8-27b"
        if not (self.root / model).is_dir():
            self.skipTest("Qwen3.8 is not installed")
        conversations = [
            [("user", "hi")],
            [("system", "  Be brief.  \n"), ("user", "\n one \n"), ("assistant", "  ans "), ("user", "two")],
            [("user", "one"), ("assistant", "<think>\nlet me see\n</think>\n\nans"), ("user", "two")],
            [("user", "one"), ("assistant", "step by step\n</think>\n\nans"), ("user", "two")],
            [("user", "q"), ("assistant", "calling"), ("tool", "r1"), ("tool", "r2"),
             ("assistant", "done"), ("user", "next")],
            [("system", "   "), ("user", "x")],
        ]
        for conversation in conversations:
            with self.subTest(conversation=conversation):
                self.assertEqual(render(model, conversation),
                                 self.official(model, conversation, split_reasoning=True))

    def test_qwen3_5_27b_drops_old_reasoning_and_has_no_effort_like_the_official_template(self):
        model = "qwen3.5-27b"
        if not (self.root / model).is_dir():
            self.skipTest("Qwen3.5-27B is not installed")
        conversations = [
            [("user", "hi")],
            [("system", "  Be brief.  \n"), ("user", "\n one \n"), ("assistant", "  ans "), ("user", "two")],
            # The reasoning of a reply before the last user message is not kept; one after it is.
            [("user", "one"), ("assistant", "<think>\nlet me see\n</think>\n\nans"), ("user", "two")],
            [("user", "one"), ("assistant", "step by step\n</think>\n\nans"), ("user", "two")],
            [("user", "q"), ("assistant", "<think>\nplan\n</think>\n\ncalling"), ("tool", "r1"), ("tool", "r2")],
            [("user", "q"), ("assistant", "calling"), ("tool", "r1"), ("tool", "r2"),
             ("assistant", "done"), ("user", "next")],
            [("system", "   "), ("user", "x")],
        ]
        for conversation in conversations:
            for thinking in (True, False):
                with self.subTest(conversation=conversation, thinking=thinking):
                    self.assertEqual(render(model, conversation, thinking=thinking),
                                     self.official(model, conversation, split_reasoning=True,
                                                   enable_thinking=thinking))
        # The effort is a value its template ignores.
        self.assertEqual(render(model, conversations[0], effort="low"), render(model, conversations[0]))

    def test_qwen3_5_thinking_and_effort_match_the_official_template(self):
        model = "qwen3.8-27b"
        if not (self.root / model).is_dir():
            self.skipTest("Qwen3.8 is not installed")
        conversations = [
            [("user", "hi")],
            [("system", "Be brief."), ("user", "one"), ("assistant", "step\n</think>\n\nans"), ("user", "two")],
        ]
        for conversation in conversations:
            for thinking in (True, False):
                for effort in ("xhigh", "medium", "low"):
                    with self.subTest(conversation=conversation, thinking=thinking, effort=effort):
                        self.assertEqual(
                            render(model, conversation, thinking=thinking, effort=effort),
                            self.official(model, conversation, split_reasoning=True,
                                          enable_thinking=thinking, reasoning_effort=effort))

    def test_qwen3_5_tools_and_their_results_match_the_official_template(self):
        from moirai.chat_templates import render_segments, tool_response_segments
        model = "qwen3.8-27b"
        if not (self.root / model).is_dir():
            self.skipTest("Qwen3.8 is not installed")
        tools = [{"type": "function", "function": {
            "name": "clock/now", "description": "The time, in zone é.",
            "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": []}}}]
        text = lambda segments: "".join(value for _, value in segments)
        for conversation in ([("user", "time?")], [("system", " Be brief. "), ("user", "time?")]):
            for thinking in (True, False):
                with self.subTest(conversation=conversation, thinking=thinking):
                    start = text(render_segments(model, conversation, thinking, tools=tools))
                    self.assertEqual(start, self.official(model, conversation, enable_thinking=thinking,
                                                          tools=tools))
        # A reply that calls two tools, and their results in one turn, as the template writes them.
        reply = ("need the time\n</think>\n\nLet me check.\n\n<tool_call>\n<function=clock/now>\n"
                 "<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n"
                 "<function=clock/now>\n</function>\n</tool_call>")
        calls = [{"function": {"name": "clock/now", "arguments": {"zone": "UTC"}}},
                 {"function": {"name": "clock/now", "arguments": {}}}]
        messages = [{"role": "user", "content": "time?"},
                    {"role": "assistant", "content": "Let me check.", "reasoning_content": "need the time",
                     "tool_calls": calls},
                    {"role": "tool", "content": " 12:00 "}, {"role": "tool", "content": "x"}]
        folder = self.root / model
        template = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", (folder / "chat_template.jinja").read_text())
        environment = self.jinja2.Environment(
            loader=self.jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
        official = environment.from_string(template).render(
            messages=messages, add_generation_prompt=True, tools=tools)
        prompt = text(render_segments(model, [("user", "time?")], True, tools=tools))
        self.assertEqual(prompt + reply + text(tool_response_segments(model, [" 12:00 ", "x"], True)), official)

    def test_qwen3_5_history_with_tool_calls_matches_the_official_template(self):
        from moirai.chat_templates import render_segments
        model = "qwen3.8-27b"
        if not (self.root / model).is_dir():
            self.skipTest("Qwen3.8 is not installed")
        tools = [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {}}}]
        arguments = [{"zone": "UTC", "n": 3, "flag": True, "items": [1, "a"], "nested": {"k": None}},
                     {}]
        calls = json.dumps([{"name": "t", "arguments": arguments[0]}, {"name": "u", "arguments": arguments[1]}])
        history = [("user", "q"),
                   ("assistant", "step\n</think>\n\nChecking."), ("tool_calls", calls),
                   ("tool", " r1 "), ("tool", "r2"),
                   ("assistant", "\n</think>\n"), ("tool_calls", json.dumps([{"name": "t", "arguments": {}}])),
                   ("tool", "r3")]
        official_messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "step", "tool_calls": [
                {"function": {"name": "t", "arguments": arguments[0]}},
                {"function": {"name": "u", "arguments": arguments[1]}}]},
            {"role": "tool", "content": " r1 "}, {"role": "tool", "content": "r2"},
            {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [
                {"function": {"name": "t", "arguments": {}}}]},
            {"role": "tool", "content": "r3"}]
        template = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "",
                          (self.root / model / "chat_template.jinja").read_text())
        environment = self.jinja2.Environment(
            loader=self.jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
        official = environment.from_string(template).render(
            messages=official_messages, add_generation_prompt=True, tools=tools)
        mine = "".join(value for _, value in render_segments(model, history, tools=tools))
        self.assertEqual(mine, official)

    def test_granite_42_tools_and_history_match_its_official_template(self):
        from moirai.chat_templates import render_segments
        model = "granite-4.2-8b"
        if not (self.root / model).is_dir():
            self.skipTest("Granite 4.2 is not installed")
        tools = [{"type": "function", "function": {
            "name": "clock/now", "description": "The time.",
            "parameters": {"type": "object", "properties": {"zone": {"type": "string"}},
                           "required": ["zone"]}}}]
        text = lambda segments: "".join(value for _, value in segments)
        for conversation in ([("user", "time?")],
                              [("system", " Be brief. "), ("user", "time?")]):
            for thinking in (True, False):
                with self.subTest(conversation=conversation, thinking=thinking):
                    self.assertEqual(
                        text(render_segments(model, conversation, thinking, tools=tools)),
                        self.official(model, conversation, enable_thinking=thinking, tools=tools))
        arguments = {"zone": "UTC", "count": 3, "enabled": True, "items": [1, "a"]}
        history = [
            ("user", "time?"),
            ("assistant", "step\n</think>\n\nChecking."),
            ("tool_calls", json.dumps([
                {"name": "clock/now", "arguments": arguments}
            ])),
            ("tool", " 12:00 "),
            ("assistant", "\n</think>\n"),
            ("tool_calls", json.dumps([
                {"name": "clock/now", "arguments": {}}
            ])),
            ("tool", "again"),
        ]
        official_messages = [
            {"role": "user", "content": "time?"},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "step",
             "tool_calls": [{"function": {"name": "clock/now", "arguments": arguments}}]},
            {"role": "tool", "content": " 12:00 "},
            {"role": "assistant", "content": "", "reasoning_content": "",
             "tool_calls": [{"function": {"name": "clock/now", "arguments": {}}}]},
            {"role": "tool", "content": "again"},
        ]
        template = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "",
                          (self.root / model / "chat_template.jinja").read_text())
        environment = self.jinja2.Environment(
            loader=self.jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
        official = environment.from_string(template).render(
            messages=official_messages, add_generation_prompt=True, tools=tools)
        self.assertEqual(text(render_segments(model, history, tools=tools)), official)

    def test_devstral_default_system_and_joined_turns_match(self):
        model = "devstral-2-123b-instruct-2512"
        if not (self.root / model).is_dir():
            self.skipTest("Devstral is not installed")
        conversations = [
            [("user", "one")],
            [("user", "one"), ("user", "more"), ("assistant", "ans"), ("assistant", "again"),
             ("user", "two")],
            [("system", "Be brief."), ("user", "one"), ("assistant", "ans"), ("tool", "result"),
             ("assistant", "fin"), ("user", "two")],
        ]
        for conversation in conversations:
            with self.subTest(conversation=conversation):
                self.assertEqual(render(model, conversation), self.official(model, conversation))


if __name__ == "__main__":
    unittest.main()
