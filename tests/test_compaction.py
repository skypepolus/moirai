import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
try:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
except ImportError:  # optional: see requirements-test.txt
    raise unittest.SkipTest("the tokenizers package is not installed")

from moirai import compaction, wire
from moirai.coordinator import Coordinator, EngineError, _session_usage
from moirai.ownership import OwnershipError


class CompactionTests(unittest.TestCase):
    def setUp(self):
        # These tests use mock sessions; never let them remove anything under the real session root.
        patcher = mock.patch("moirai.coordinator._discard_engine_session")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.conversation_directory = str(Path(self.directory.name) / "conversation")
        Path(self.conversation_directory).mkdir(mode=0o700)
        self.tokenizer = Path(self.directory.name) / "tokenizer.json"
        real = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "rendered": 2},
                                  unk_token="[UNK]"))
        real.pre_tokenizer = Whitespace()
        real.save(str(self.tokenizer))
        self.config = {
            "tokenizer": str(self.tokenizer), "context_tokens": 1000,
            "reserve_tokens": 200, "recent_messages": 4,
            "summary_max_chars": 20000,
        }

    def test_validation_and_budget_trigger_are_explicit(self):
        with mock.patch.dict(compaction.CATALOG, {
                    "test-template": {"style": "chatml"}}):
            compaction.validate_config(
                self.config, "test-template")
        with self.assertRaisesRegex(ValueError, "context_tokens"):
            compaction.validate_config(
                dict(self.config, context_tokens=100), "granite-4.0-h-small")
        tokenizer = mock.Mock()
        tokenizer.encode.return_value.ids = list(range(801))
        with mock.patch.object(compaction, "tokenizer_instance", return_value=tokenizer), \
                mock.patch.object(compaction, "render_chat_template",
                                  return_value="rendered"):
            self.assertTrue(compaction.needed(
                self.config, "granite-4.0-h-small", [("user", "hello")]))
            tokenizer.encode.return_value.ids = list(range(800))
            self.assertFalse(compaction.needed(
                self.config, "granite-4.0-h-small", [("user", "hello")]))

    def test_without_context_tokens_the_engines_limit_is_the_context(self):
        auto = {"tokenizer": self.config["tokenizer"], "reserve_tokens": 6000, "summary_max_chars": 12000}
        with mock.patch.dict(compaction.CATALOG, {"test-template": {"style": "chatml"}}):
            compaction.validate_config(auto, "test-template")
            for bad, message in ((dict(auto, reserve_tokens=100), "reserve_tokens"),
                                 (dict(auto, summary_chunk_chars=100), "summary_chunk_chars"),
                                 (dict(auto, managed_only="yes"), "managed_only"),
                                 (dict(auto, post_turn_fraction=0), "post_turn_fraction"),
                                 (dict(auto, post_turn_fraction=1.1), "post_turn_fraction")):
                with self.assertRaisesRegex(ValueError, message):
                    compaction.validate_config(bad, "test-template")
        self.assertEqual(compaction.budget(auto, 65536), 59536)
        self.assertIsNone(compaction.budget(auto, None), "an engine that does not say its limit is not judged")
        self.assertIsNone(compaction.budget(auto, 6400), "a context too small to judge is left alone")
        self.assertEqual(compaction.budget(dict(auto, context_tokens=1000, reserve_tokens=200), 65536), 800)
        tokenizer = mock.Mock()
        tokenizer.encode.return_value.ids = list(range(59537))
        with mock.patch.object(compaction, "tokenizer_instance", return_value=tokenizer), \
                mock.patch.object(compaction, "render_chat_template", return_value="rendered"):
            self.assertTrue(compaction.needed(auto, "granite-4.0-h-small", [("user", "hello")], 65536))
            self.assertFalse(compaction.needed(auto, "granite-4.0-h-small", [("user", "hello")], None))
            tokenizer.encode.return_value.ids = list(range(59536))
            self.assertFalse(compaction.needed(auto, "granite-4.0-h-small", [("user", "hello")], 65536))

    def test_post_turn_checkpoint_uses_the_engine_usage_at_the_configured_fraction(self):
        config = dict(self.config, post_turn_fraction=0.5)
        self.assertFalse(compaction.post_turn_needed(config, 499, 2000))
        self.assertTrue(compaction.post_turn_needed(config, 500, 2000))
        extended = dict(config, context_tokens=524288)
        self.assertFalse(compaction.post_turn_needed(extended, 262143, 278528))
        self.assertTrue(compaction.post_turn_needed(extended, 262144, 278528))
        muse = dict(config, context_tokens=1048576)
        self.assertFalse(compaction.post_turn_needed(muse, 524287, 1048576))
        self.assertTrue(compaction.post_turn_needed(muse, 524288, 1048576))
        automatic = {key: value for key, value in config.items() if key != "context_tokens"}
        self.assertFalse(compaction.post_turn_needed(automatic, 999, 2000))
        self.assertTrue(compaction.post_turn_needed(automatic, 1000, 2000))

    def test_pending_tool_continuation_keeps_room_for_the_next_live_summary(self):
        config = dict(self.config, context_tokens=65536, summary_max_chars=512)
        used = 34000
        self.assertTrue(compaction.pending_tool_room(config, used, 65536, 1000))
        self.assertFalse(compaction.pending_tool_room(config, used, 65536, 50000))
        active = dict(config, context_tokens=524288, summary_max_chars=12000)
        self.assertFalse(
            compaction.pending_tool_room(active, 262526, 278528, 0),
            "the configured managed window is larger than Granite's active engine limit")
        self.assertTrue(
            compaction.pending_tool_room(active, 262526, 524288, 0),
            "Qwen's full 512K engine has room for the tool result and later summary")

    def test_tool_continuation_projects_encoded_wire_tokens(self):
        tokenizer = mock.Mock()
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: mock.Mock(
            ids=list(range({"hello": 3, "x": 2}[text])))
        framed = wire.encode_segments([
            ("text", "hello"), ("control", "<think>"), ("text", "x"),
        ])
        with mock.patch.object(compaction, "tokenizer_instance", return_value=tokenizer):
            self.assertEqual(compaction.wire_tokens(self.config, framed), 6)

    def test_split_keeps_a_pending_tool_call_with_its_assistant_reply(self):
        messages = [
            ("user", "first"), ("assistant", "done"),
            ("user", "second"), ("assistant", "Checking."),
            ("tool_calls", '[{"name":"read_file","arguments":{}}]'),
        ]
        old, recent = compaction.split(
            dict(self.config, recent_messages=2), messages)
        self.assertEqual(old, messages[:3])
        self.assertEqual(recent, messages[3:])
        longer = [
            ("assistant", "orphaned reply"), ("user", "second"),
            ("assistant", "Checking."), ("tool_calls", "call"),
        ]
        old, recent = compaction.split(
            dict(self.config, recent_messages=4), longer)
        self.assertEqual(old, longer[:1])
        self.assertEqual(recent, longer[1:])

    def test_session_usage_reads_absolute_offsets_and_context_limit(self):
        session = "00000000000000AA"
        directory = Path(self.directory.name) / session
        directory.mkdir()
        meta = bytearray(56)
        meta[:8] = b"MOIRAE01"
        meta[8:12] = (4).to_bytes(4, "little")
        meta[24:32] = (7).to_bytes(8, "little")
        meta[32:40] = (507).to_bytes(8, "little")
        meta[48:52] = (1000).to_bytes(4, "little")
        (directory / "context.meta").write_bytes(meta)
        self.assertEqual(_session_usage(self.directory.name, session), (500, 1000))

    def test_a_summary_request_takes_what_fits_the_context_with_the_summary_before_it(self):
        config = {"summary_max_chars": 12000, "summary_chunk_chars": 36000}
        self.assertEqual(compaction.chunk_chars({"summary_max_chars": 12000}, 65536), 12000, "not set: one summary's worth")
        self.assertEqual(compaction.chunk_chars(config, 65536), 36000)
        self.assertEqual(compaction.chunk_chars(config, 50000), 50000 - 2 * 12000 - 4096)
        self.assertEqual(compaction.chunk_chars(config, 32768), 12000, "never below what one summary takes")
        self.assertEqual(compaction.chunk_chars(dict(config, context_tokens=50000), 65536), 50000 - 2 * 12000 - 4096)
        self.assertEqual(compaction.chunk_chars(config), 36000, "an unknown limit leaves the configured size")

    def test_optional_fields_take_their_documented_defaults(self):
        minimal = {"tokenizer": self.config["tokenizer"], "context_tokens": 4096}
        with mock.patch.dict(compaction.CATALOG, {"test-template": {"style": "chatml"}}):
            compaction.validate_config(minimal, "test-template")
        tokenizer = mock.Mock()
        tokenizer.encode.return_value.ids = list(range(2049))
        with mock.patch.object(compaction, "tokenizer_instance", return_value=tokenizer), \
                mock.patch.object(compaction, "render_chat_template", return_value="rendered"):
            self.assertTrue(compaction.needed(minimal, "granite-4.0-h-small", [("user", "hello")]))
            tokenizer.encode.return_value.ids = list(range(2048))
            self.assertFalse(compaction.needed(minimal, "granite-4.0-h-small", [("user", "hello")]))
        messages = [("user", "u%d" % i) for i in range(10)]
        old, recent = compaction.split(minimal, messages)
        self.assertEqual(recent, messages[-6:])
        self.assertEqual(compaction.option(minimal, "summary_max_chars"), 12000)
        self.assertEqual(compaction.option(
            dict(minimal, context_tokens=1048576), "summary_max_chars"), 262144)
        self.assertEqual(compaction.option(
            dict(minimal, context_tokens=2097152), "summary_max_chars"), 400000)

    def test_split_preserves_recent_turns_and_summary_is_bounded(self):
        messages = [("user", "u%d" % i) for i in range(10)]
        old, recent = compaction.split(self.config, messages)
        self.assertEqual(old, messages[:6])
        self.assertEqual(recent, messages[-4:])
        request = compaction.summary_messages(old, 20000)
        self.assertEqual(request[0][0], "user")
        self.assertIn("u0", request[0][1])
        with self.assertRaisesRegex(OwnershipError, "too large"):
            compaction.summary_messages(old, 10)
        paired = [(role, str(i)) for i, role in enumerate(
            ["user", "assistant", "user", "assistant", "user"])]
        old, recent = compaction.split(dict(self.config, recent_messages=2), paired)
        self.assertEqual(recent[0][0], "user")
        self.assertEqual(old + recent, paired)

    def test_compacted_messages_keep_canonical_summary_separate(self):
        recent = [("user", "latest"), ("assistant", "reply")]
        result = compaction.compacted_messages("  verified summary  ", recent)
        self.assertEqual(result[0][0], "system")
        self.assertIn("verified summary", result[0][1])
        self.assertEqual(result[1:], recent)
        with self.assertRaisesRegex(OwnershipError, "empty"):
            compaction.compacted_messages(" ", recent)

    def test_zamba2_template_carries_the_summary_as_a_system_turn(self):
        from moirai.chat_templates import render_segments
        compacted = compaction.compacted_messages("verified summary", [("user", "latest")])
        segments = render_segments("zamba2-7b-instruct", compacted)
        self.assertEqual(segments[0], ("control", "<|im_start|>"))
        self.assertTrue(segments[1][1].startswith("system\nEarlier conversation summary"))
        self.assertIn("verified summary", segments[1][1])
        self.assertEqual(segments[2], ("control", "<|im_end|>"))
        self.assertEqual(segments[-2:], [("control", "<|im_start|>"), ("text", "assistant\n")])

    def test_coordinator_rebuilds_session_after_successful_summary(self):
        models = {
            "model": {
                "chat_template": "granite-4.0-h-small",
                "session_create": "create", "backend": "backend",
                "input_frontend": "input", "output_frontend": "output",
                "shutdown": "shutdown",
                "compaction": self.config,
            },
        }
        with mock.patch.object(compaction, "validate_config"):
            coordinator = Coordinator(models)
        old = mock.Mock(id="0000000000000001")
        old.close.return_value = True
        summary = mock.Mock(id="0000000000000002")
        summary.events.return_value = iter([
            ("text", "Preserve project X."), ("end", "ETX")])
        summary.close.return_value = True
        replacement = mock.Mock(id="ABCDEF1234567890")
        coordinator._session = old
        coordinator._conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        with mock.patch("moirai.coordinator.Session",
                        side_effect=[summary, replacement]), \
                mock.patch("moirai.coordinator._discard_engine_session") as discard, \
                mock.patch("moirai.coordinator._frame_prompt",
                           return_value=(b"summary", True)):
            result = coordinator._compact(
                "model", [("user", "old fact")], self.config)
        self.assertEqual(result, "Preserve project X.")
        old.close.assert_called_once()
        self.assertIs(coordinator._session, replacement)
        self.assertTrue(replacement.managed)
        coordinator._conversation.replace_link.assert_called_once_with(
            "0000000000000001", replacement, coordinator.session_root, None)
        self.assertEqual([call.args[1] for call in discard.call_args_list],
                         ["0000000000000002", "0000000000000001"])

    def summarize_with(self, events):
        coordinator = Coordinator({"model": {"session_create": "c", "backend": "b", "input_frontend": "i",
                                             "output_frontend": "o", "shutdown": "s"}})
        session = mock.Mock(id="0000000000000002")
        session.events.return_value = iter(events)
        session.close.return_value = True
        with mock.patch("moirai.coordinator.Session", return_value=session), \
                mock.patch("moirai.coordinator._frame_prompt", return_value=(b"x", True)):
            return coordinator._summarize("model", [("user", "q")], self.config)

    def test_a_summary_the_generation_cap_cut_off_is_kept_up_to_its_last_whole_sentence(self):
        self.assertEqual(self.summarize_with([("text", "Goal: ship. Use port 5433. The deadline is the 14"),
                                              ("end", "ETB")]), "Goal: ship. Use port 5433.")
        self.assertEqual(self.summarize_with([("text", "- one\n- two\n- thr"), ("end", "ETB")]), "- one\n- two")
        self.assertEqual(self.summarize_with([("text", "Complete."), ("end", "ETX")]), "Complete.")
        self.assertEqual(self.summarize_with([("text", "no sentence end"), ("end", "ETX")]), "no sentence end")
        for events in ([("text", "no end of any sentence"), ("end", "ETB")], [("end", "ETB")],
                       [("text", "Done."), ("end", "CAN")]):
            with self.subTest(events=events), self.assertRaises(EngineError):
                self.summarize_with(events)

    def test_explicit_reasoning_is_not_part_of_a_summary(self):
        self.assertEqual(self.summarize_with([
            ("control", "<think>"), ("text", "private analysis " * 2000),
            ("control", "</think>"), ("text", "Keep the project goal."),
            ("end", "ETX"),
        ]), "Keep the project goal.")

    def test_long_prefixes_are_summarized_in_runs_after_the_summary_before_them(self):
        messages = [("user", "x" * 100)] * 7  # each serializes to 107 characters
        runs = compaction.chunks(messages, 500)
        self.assertEqual([len(run) for run in runs], [4, 3], "four fit 500 characters with their joins")
        self.assertEqual(sum(runs, []), messages)
        with self.assertRaisesRegex(OwnershipError, "too large"):
            compaction.chunks([("user", "short"), ("user", "y" * 600)], 500)
        first = compaction.summary_messages(runs[0], 500)[0][1]
        later = compaction.summary_messages(runs[1], 500, "the summary so far")[0][1]
        self.assertNotIn("[earlier summary]", first)
        self.assertIn("<earlier_conversation>\n[earlier summary]\nthe summary so far\n\n[user]\n", later)

    def test_a_stored_summary_applies_only_to_the_history_it_covers(self):
        coordinator = Coordinator({})
        coordinator._conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        messages = [("user", "one"), ("assistant", "two"), ("user", "three")]
        coordinator._rolling = {"conversation": "1234567890ABCDEF", "covers": 2,
                                "digest": compaction.digest(messages[:2]), "summary": "s", "engine": "E"}
        self.assertIsNotNone(coordinator._rolling_summary(messages))
        self.assertIsNone(coordinator._rolling_summary([("user", "other"), *messages[1:]]))
        self.assertIsNone(coordinator._rolling_summary(messages[:2]), "a new message must follow it")
        coordinator._conversation = mock.Mock(id="FEDCBA0987654321", directory=self.conversation_directory)
        self.assertIsNone(coordinator._rolling_summary(messages))

    def switch_state(self, other_model):
        coordinator = Coordinator({})
        coordinator.models["target"] = {"chat_template": "devstral-2-123b-instruct-2512"}
        conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        conversation.made_for_other_model.return_value = other_model
        coordinator._conversation = conversation
        messages = [("user", "one"), ("assistant", "two"), ("user", "three")]
        coordinator._rolling = {"conversation": "1234567890ABCDEF", "covers": 2,
                                "digest": compaction.digest(messages[:2]), "summary": "s",
                                "engine": "ABCDEF1234567890"}
        return coordinator, conversation, messages

    def test_a_switch_replays_the_whole_conversation_when_it_fits_the_new_model(self):
        coordinator, conversation, messages = self.switch_state(True)
        with mock.patch.object(compaction, "needed", return_value=False):
            result = coordinator._maybe_compact(
                "target", "devstral-2-123b-instruct-2512", messages, False, self.config)
        self.assertEqual(result, (messages, False, None, False), "the summary is left unused")
        conversation.made_for_other_model.assert_called_once_with(
            "ABCDEF1234567890", "target", coordinator.models["target"], coordinator.session_root)
        self.assertEqual(coordinator._rolling["summary"], "s", "and kept for later")

    def test_a_switch_uses_the_summary_when_the_whole_conversation_does_not_fit(self):
        coordinator, _, messages = self.switch_state(True)
        # The whole conversation is too long; the summary and what follows it are not.
        with mock.patch.object(compaction, "needed", side_effect=[True, False]):
            prompt, reuse, summary, compacted = coordinator._maybe_compact(
                "target", "devstral-2-123b-instruct-2512", messages, False, self.config)
        self.assertEqual(summary, "s")
        self.assertEqual((reuse, compacted), (False, False))
        self.assertEqual([role for role, _ in prompt], ["system", "user"])
        self.assertIn("s", prompt[0][1])
        self.assertEqual(prompt[1], ("user", "three"))

    def test_a_summary_made_for_the_same_model_is_used_even_when_the_conversation_fits(self):
        coordinator, _, messages = self.switch_state(False)
        with mock.patch.object(compaction, "needed", return_value=False) as needed:
            prompt, _, summary, _ = coordinator._maybe_compact(
                "target", "devstral-2-123b-instruct-2512", messages, False, self.config)
        self.assertEqual(summary, "s")
        self.assertEqual(prompt[1:], [("user", "three")])
        self.assertEqual(needed.call_count, 1, "only the summarized prompt is measured")

    def test_a_link_is_for_another_model_only_when_it_names_one(self):
        from types import SimpleNamespace
        from moirai.conversation import Conversation

        with tempfile.TemporaryDirectory() as root:
            root = Path(root) / "ownership"
            root.mkdir(mode=0o700)
            (root / "1234567890ABCDEF").mkdir(mode=0o700)
            conversation = Conversation(str(root), "1234567890ABCDEF", create=True)
            try:
                small, large = {"chat_template": "qwen2.5-32b"}, {"chat_template": "devstral-2-123b-instruct-2512"}
                conversation.add_link(SimpleNamespace(id="AAAAAAAAAAAAAAAA", model="small", cfg=small),
                                      self.directory.name, None)
                check = conversation.made_for_other_model
                self.assertFalse(check("AAAAAAAAAAAAAAAA", "small", small, self.directory.name))
                self.assertTrue(check("AAAAAAAAAAAAAAAA", "large", large, self.directory.name))
                self.assertTrue(check("AAAAAAAAAAAAAAAA", "small", dict(small, x=1), self.directory.name),
                                "the same name with another configuration is another model")
                self.assertTrue(check("BBBBBBBBBBBBBBBB", "large", large, self.directory.name),
                                "an engine session that is not linked is of unknown origin")
            finally:
                conversation.close()

    def test_retrieval_options_are_validated(self):
        template = "devstral-2-123b-instruct-2512"
        good = {"model_dir": "~/m", "native_bin": "b", "native_weights": "w"}
        compaction.validate_config(dict(self.config, retrieval=good), template)
        compaction.validate_config(dict(self.config, retrieval={"mode": "lexical"}), template)
        for broken in ([], {}, dict(good, extra=1), dict(good, mode="fuzzy"), dict(good, limit=0),
                       dict(good, limit=9), dict(good, limit=True), dict(good, min_score=2),
                       dict(good, provider="remote"), {"model_dir": "m"},
                       {"model_dir": "m", "provider": "python", "native_bin": "b"}):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                compaction.validate_config(dict(self.config, retrieval=broken), template)

    def test_transfer_options_are_for_models_that_never_compact_a_live_session(self):
        for template in ("mamba-codestral-7b", "rwkv7-1.5b-20260805", "devstral-2-123b-instruct-2512"):
            compaction.validate_config(dict(self.config), template, transfer=True)
        for template in ("bitnet-b1.58-2b-4t", "deepseek-v2-lite-chat", "jamba-v0.1"):
            with self.assertRaisesRegex(ValueError, "replayable"):
                compaction.validate_config(dict(self.config), template, transfer=True)
        with self.assertRaisesRegex(ValueError, "compaction requires"):
            compaction.validate_config(dict(self.config), "mamba-codestral-7b")
        with self.assertRaisesRegex(ValueError, "already covers a transfer"):
            Coordinator({"m": {"chat_template": "devstral-2-123b-instruct-2512",
                               "compaction": self.config, "transfer": self.config}})
        Coordinator({"m": {"chat_template": "mamba-codestral-7b", "transfer": self.config}})

    def test_a_live_transfer_session_is_never_compacted_but_a_new_one_is_seeded(self):
        coordinator, messages, config = self.retrieval_state()
        with mock.patch.object(compaction, "needed", return_value=True), \
                mock.patch.object(coordinator, "_compact") as compact:
            result = coordinator._maybe_compact("target", "mamba-codestral-7b", messages, True, config,
                                                keep_live=True)
            compact.assert_not_called()
        self.assertEqual(result, (messages, True, None, False))
        with mock.patch.object(compaction, "needed", return_value=False):
            prompt, reuse, summary, _ = coordinator._maybe_compact(
                "target", "mamba-codestral-7b", messages, False, config, keep_live=True)
        self.assertEqual((reuse, summary), (False, "A summary."))
        self.assertIn("Biscuit", prompt[0][1])

    def retrieval_state(self, mode="lexical", reuse_live=False):
        coordinator = Coordinator({})
        coordinator.models["target"] = {"chat_template": "devstral-2-123b-instruct-2512"}
        conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        conversation.made_for_other_model.return_value = False
        coordinator._conversation = conversation
        coordinator._session = mock.Mock(id="ABCDEF1234567890")
        messages = [("user", "My cat is called Biscuit."), ("assistant", "Noted."),
                    ("user", "The deadline is the 14th of March."), ("assistant", "Noted."),
                    ("user", "filler one"), ("assistant", "filler two"), ("user", "filler three"),
                    ("assistant", "filler four"), ("user", "What is my cat called?")]
        coordinator._rolling = {"conversation": conversation.id, "covers": 4,
                                "digest": compaction.digest(messages[:4]), "summary": "A summary.",
                                "engine": coordinator._session.id if reuse_live else "0000000000000000"}
        return coordinator, messages, dict(self.config, retrieval={"model_dir": "m", "mode": mode})

    def test_a_session_seeded_from_a_summary_also_gets_the_messages_that_match_the_question(self):
        coordinator, messages, config = self.retrieval_state()
        with mock.patch.object(compaction, "needed", return_value=False):
            prompt, reuse, summary, compacted = coordinator._maybe_compact(
                "target", "devstral-2-123b-instruct-2512", messages, False, config)
        self.assertEqual((reuse, summary, compacted), (False, "A summary.", False))
        self.assertEqual(prompt[0][0], "system")
        self.assertIn("A summary.", prompt[0][1])
        self.assertIn("[user]\nMy cat is called Biscuit.", prompt[0][1])
        self.assertNotIn("March", prompt[0][1], "only what bears on the question")
        self.assertEqual(prompt[1:], messages[4:], "the messages after the summary follow as they were")
        self.assertEqual(len([role for role, _ in prompt if role == "system"]), 1)

    def test_compacting_now_also_offers_the_messages_that_match(self):
        coordinator, messages, config = self.retrieval_state()
        coordinator._rolling = None
        with mock.patch.object(compaction, "needed", return_value=True), \
                mock.patch.object(coordinator, "_compact", return_value="Fresh summary."):
            prompt, _, summary, compacted = coordinator._maybe_compact(
                "target", "devstral-2-123b-instruct-2512", messages, False,
                dict(config, recent_messages=2))
        self.assertTrue(compacted)
        self.assertIn("Fresh summary.", prompt[0][1])
        self.assertIn("Biscuit", prompt[0][1])
        self.assertEqual(prompt[1:], messages[-1:], "split leaves no assistant message first")

    def test_per_turn_excerpts_go_before_the_question_of_a_live_session_that_holds_the_summary(self):
        coordinator, messages, config = self.retrieval_state(reuse_live=True)
        per_turn = dict(config, retrieval=dict(config["retrieval"], per_turn=True))
        preface = coordinator._live_excerpts("target", per_turn, messages)
        self.assertIn("[user]\nMy cat is called Biscuit.", preface)
        self.assertNotIn("March", preface)
        self.assertTrue(preface.endswith("\n\nThe question:\n"))
        self.assertEqual(coordinator._live_excerpts("target", config, messages), "", "opt-in")
        self.assertEqual(coordinator._live_excerpts("target", per_turn, messages[:4] + [("user", "zebra?")]), "")
        other, _, _ = self.retrieval_state(reuse_live=False)
        self.assertIn("Biscuit", other._live_excerpts(
            "target", per_turn, messages), "an exact live session can repair a stale summary engine")
        coordinator.models["target"]["history_memory"] = {}
        self.assertIn("Biscuit", coordinator._live_excerpts(
            "target", per_turn, messages, client_tools=True))
        self.assertEqual(coordinator._live_excerpts("target", per_turn, messages), "")
        with self.assertRaises(ValueError):
            compaction.validate_retrieval({"mode": "lexical", "per_turn": "yes"})

    def test_the_excerpts_lead_the_new_message_a_live_session_is_sent(self):
        from moirai.coordinator import _frame_prompt
        self.assertEqual(_frame_prompt("t", [("user", "q")], True, "ctx\n"), (b"\x02\x1ectx\nq\x1a\x03", False))
        self.assertEqual(_frame_prompt("t", [("user", "q")], True), (b"\x02\x1eq\x1a\x03", False))

    def test_a_live_session_that_holds_the_summary_gets_no_excerpts(self):
        coordinator, messages, config = self.retrieval_state(reuse_live=True)
        with mock.patch.object(compaction, "needed", return_value=False):
            prompt, reuse, _, _ = coordinator._maybe_compact(
                "target", "devstral-2-123b-instruct-2512", messages, True, config)
        self.assertTrue(reuse)
        self.assertNotIn("Biscuit", prompt[0][1])

    def test_nothing_is_offered_without_a_match_or_when_the_model_has_its_own_history_tool(self):
        coordinator, messages, config = self.retrieval_state()
        self.assertEqual(coordinator._excerpts("target", config, messages[:4], "zebra crossing"), [])
        coordinator.models["target"]["history_memory"] = {}
        self.assertEqual(coordinator._excerpts("target", config, messages[:4], "my cat"), [])
        recalled = coordinator._excerpts("target", config, messages[:4], "my cat", client_tools=True)
        self.assertEqual(recalled[0][1], "user")
        self.assertIn("Biscuit", recalled[0][2])
        coordinator.models["target"].pop("history_memory")
        self.assertEqual(coordinator._excerpts("target", dict(self.config), messages[:4], "my cat"), [])

    def test_a_retrieval_failure_costs_the_excerpts_and_not_the_turn(self):
        coordinator, messages, config = self.retrieval_state(mode="semantic")
        with mock.patch("moirai.history_vectors._embedding", side_effect=OwnershipError("no embedder")):
            self.assertEqual(coordinator._excerpts("target", config, messages[:4], "my cat"), [])

    def test_a_saved_summary_is_read_back_only_when_it_is_private_and_well_formed(self):
        directory = self.conversation_directory
        state = {"covers": 4, "digest": compaction.digest([("user", "a")]), "summary": "s \u00e9",
                 "engine": "ABCDEF1234567890"}
        self.assertIsNone(compaction.load_state(directory))
        compaction.save_state(directory, state)
        path = Path(directory) / compaction.STATE_FILE
        self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
        self.assertEqual(compaction.load_state(directory), state)
        for broken in ({"covers": 0}, {"covers": True}, {"digest": "x"}, {"summary": " "}, {"engine": "E"},
                       {"extra": 1}):
            path.write_text(json.dumps(dict({"version": 1, **state}, **broken)))
            path.chmod(0o600)
            self.assertIsNone(compaction.load_state(directory), broken)
        path.write_text("{")
        self.assertIsNone(compaction.load_state(directory))
        path.write_text(json.dumps({"version": 1, **state}))
        path.chmod(0o644)
        self.assertIsNone(compaction.load_state(directory), "a file others can read is not trusted")
        path.unlink()
        path.symlink_to(Path(directory) / "elsewhere")
        self.assertIsNone(compaction.load_state(directory))
        with self.assertRaises(ValueError):
            compaction.save_state(directory, dict(state, covers=0))
        large = dict(state, summary="\U0001f9e0" * compaction.MAX_SUMMARY_CHARS)
        compaction.save_state(directory, large)
        self.assertGreater(Path(directory, compaction.STATE_FILE).stat().st_size, 4 << 20)
        self.assertEqual(compaction.load_state(directory), large)

    def test_turn_preparation_updates_reuse_and_preserves_recent_memory_context(self):
        coordinator = Coordinator({})
        coordinator._conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        coordinator._session = mock.Mock(id="ABCDEF1234567890")
        compacted = [("system", "Earlier summary"), ("user", "recent"),
                     ("user", "current")]
        with mock.patch.object(compaction, "needed", return_value=True), \
                mock.patch.object(compaction, "split",
                                  return_value=([("user", "old")], compacted[1:])), \
                mock.patch.object(compaction, "compacted_messages",
                                  return_value=compacted), \
                mock.patch.object(coordinator, "_compact",
                                  return_value="Earlier summary"):
            result = coordinator._maybe_compact(
                "model", "granite-4.0-h-small", [("user", "old")], True, self.config)
        self.assertEqual(result, (compacted, False, "Earlier summary", True))
        with mock.patch("moirai.history_memory.initial_prompt",
                        return_value=[("text", "prompt")]) as initial:
            coordinator._turn_prompt(
                "granite-4.0-h-small", compacted, "current", False, {}, "Earlier summary")
        initial.assert_called_once_with(
            "current", "Earlier summary", [("user", "recent")])

    def test_generate_switches_to_replacement_session_and_warns(self):
        coordinator = Coordinator({})
        config = dict(self.config)
        coordinator.models["model"] = {
            "chat_template": "granite-4.0-h-small", "compaction": config,
        }
        original = mock.Mock()
        replacement = mock.Mock()
        conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        coordinator._conversation = conversation
        prompt = [("user", "old"), ("assistant", "reply"), ("user", "current")]
        with mock.patch.object(coordinator, "_select_session",
                               return_value=(original, True)), \
                mock.patch.object(coordinator, "_canonical_messages",
                                  return_value=prompt), \
                mock.patch.object(compaction, "needed", return_value=True), \
                mock.patch.object(compaction, "split",
                                  return_value=(prompt[:2], prompt[2:])), \
                mock.patch.object(compaction, "compacted_messages",
                                  return_value=[("system", "summary"), *prompt[2:]]), \
                mock.patch.object(coordinator, "_compact") as compact, \
                mock.patch.object(coordinator, "_turn_prompt",
                                  return_value=(b"prompt", True)), \
                mock.patch.object(coordinator, "_run_turn",
                                  return_value=iter([("text", "answer"),
                                                     ("end", "ETX")])) as run_turn:
            def replace(*_args):
                coordinator._session = replacement
                return "summary"
            compact.side_effect = replace
            events = list(coordinator.generate(
                "model", [("user", "current")], "1234567890ABCDEF"))
        self.assertEqual(events[0], ("session", conversation.id))
        self.assertIn("context compacted", events[1][1])
        self.assertIs(run_turn.call_args.args[0], replacement)

    def test_failed_summary_resumes_original_link_and_does_not_mask_error(self):
        models = {"model": {
            "session_create": "create", "backend": "backend",
            "input_frontend": "input", "output_frontend": "output",
            "shutdown": "shutdown",
        }}
        coordinator = Coordinator(models)
        old = mock.Mock(id="0000000000000001")
        old.close.return_value = True
        summary = mock.Mock(id="0000000000000002")
        summary.events.return_value = iter([("end", "CAN")])
        summary.close.return_value = True
        coordinator._session = old
        coordinator._conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        with mock.patch("moirai.coordinator.Session", return_value=summary), \
                mock.patch("moirai.coordinator._frame_prompt",
                           return_value=(b"summary", True)), \
                mock.patch.object(coordinator, "_start_link") as start:
            with self.assertRaisesRegex(EngineError, "did not complete normally"):
                coordinator._compact(
                    "model", [("user", "old fact")], self.config)
        start.assert_called_once_with("model", old.tools_key)

    def test_repeated_compaction_keeps_prompt_bounded_and_recent_constraints(self):
        messages = [("user", "Keep the release branch and unresolved migration task.")]
        summary = ""
        max_context = 0
        for index in range(12):
            messages.append(("assistant", "reply %d " % index + "x " * 30))
            messages.append(("user", "turn %d " % index + "x " * 30))
            old, recent = compaction.split(
                dict(self.config, recent_messages=4), messages)
            summary = json.dumps({
                "round": index,
                "constraint": "release branch",
                "unresolved": "migration task",
            })
            compacted = compaction.compacted_messages(summary, recent)
            size = sum(len(content) for _, content in compacted)
            max_context = max(max_context, size)
            self.assertLess(size, 10000)
            self.assertIn("release branch", compacted[0][1])
            self.assertIn("migration task", compacted[0][1])
            messages = compacted[1:]
        self.assertLessEqual(max_context, 10000)

    def test_replacement_failure_resumes_original_and_preserves_canonical_state(self):
        models = {"model": {
            "session_create": "create", "backend": "backend",
            "input_frontend": "input", "output_frontend": "output",
            "shutdown": "shutdown",
        }}
        coordinator = Coordinator(models)
        old = mock.Mock(id="0000000000000001")
        old.close.return_value = True
        summary = mock.Mock(id="0000000000000002")
        summary.events.return_value = iter([
            ("text", "Preserve the active migration constraint."), ("end", "ETX")])
        summary.close.return_value = True
        conversation = mock.Mock(id="1234567890ABCDEF", directory=self.conversation_directory)
        conversation.data = {"messages": [{"role": "user", "content": "canonical"}]}
        coordinator._session = old
        coordinator._conversation = conversation
        with mock.patch("moirai.coordinator.Session",
                        side_effect=[summary, RuntimeError("replacement failed")]), \
                mock.patch("moirai.coordinator._frame_prompt",
                           return_value=(b"summary", True)), \
                mock.patch.object(coordinator, "_start_link") as start:
            with self.assertRaisesRegex(RuntimeError, "replacement failed"):
                coordinator._compact(
                    "model", [("user", "older")], self.config)
        start.assert_called_once_with("model", old.tools_key)
        conversation.add_link.assert_not_called()
        self.assertEqual(conversation.data["messages"],
                         [{"role": "user", "content": "canonical"}])

    def test_a_qwen3_5_conversation_with_think_markers_can_be_replayed_but_other_controls_cannot(self):
        def conversation(*controls):
            data = {"complete": True, "replayable": True,
                    "messages": [{"role": "assistant", "content": "x", "controls": list(controls)}]}
            return mock.Mock(data=data)

        Coordinator._validate_replay("qwen3.8-27b", conversation("think", "/think"))
        with self.assertRaises(OwnershipError):
            Coordinator._validate_replay("qwen3.8-27b", conversation("think", "tool_call"))
        with self.assertRaises(OwnershipError):
            Coordinator._validate_replay("qwen2.5-32b", conversation("think"))

    def test_canonical_history_never_contains_compaction_summary(self):
        canonical = [("user", "fact"), ("assistant", "answer")]
        compacted = compaction.compacted_messages("summary", canonical[-1:])
        self.assertNotIn(compacted[0], canonical)
        self.assertEqual(canonical, [("user", "fact"), ("assistant", "answer")])


if __name__ == "__main__":
    unittest.main()
