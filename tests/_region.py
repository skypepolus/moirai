    def test_client_owned_tool_call_and_result_round_trip(self):
        self.launch({"FAKE_MOIRAE_CLIENT_TOOL": "1"})
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        reply = json.loads(self.post(
            [{"role": "user", "content": "inspect README"}],
            model="granite", moirai_session_id="new", tools=tools,
            tool_choice="auto"))
        choice = reply["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"],
                         "read_file")
        call_id = choice["message"]["tool_calls"][0]["id"]
        session_id = reply["moirai_session_id"]
        continued = json.loads(self.post([
            {"role": "tool", "tool_call_id": call_id,
             "content": "README contents"}],
            model="granite", moirai_session_id=session_id, tools=tools))
        self.assertEqual(continued["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", continued["choices"][0]["message"])

    def test_non_managed_continue_tool_round_trip_reuses_session(self):
        self.launch({"FAKE_MOIRAE_CLIENT_TOOL": "1"})
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        first_messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "Summarize README.md"},
        ]
        reply = json.loads(self.post(
            first_messages, model="granite", tools=tools, tool_choice="auto",
            stream=False))
        call = reply["choices"][0]["message"]["tool_calls"][0]
        session_before = self.active()
        continuation = first_messages + [{
            "role": "assistant",
            "content": None,
            "tool_calls": [call],
        }, {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": "# Myth of Er",
        }]
        continued = json.loads(self.post(
            continuation, model="granite", tools=tools, tool_choice="auto",
            stream=False))

        self.assertEqual(reply["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(continued["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", continued["choices"][0]["message"])
        self.assertIn("echo:", continued["choices"][0]["message"]["content"])
        self.assertEqual(self.active(), session_before)
        engine_log = (self.sessions / session_before[0] / "log").read_text()
        self.assertIn("<tool_response>", engine_log)
        self.assertIn(call["id"], engine_log)

    def test_client_tools_are_validated_and_never_executed_by_moirai(self):
        for invalid in (
                {"type": "other"},
                {"type": "function", "function": {"name": "", "parameters": {}}},
                {"type": "function", "function": {"name": "x", "parameters": []}}):
            with self.subTest(tool=invalid), self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post([{"role": "user", "content": "hello"}],
                          tools=[invalid])
            self.assertEqual(ctx.exception.code, 400)

    def test_malformed_client_tool_output_redacts_payload_and_recovers(self):
        fixture = self.launch({"FAKE_MOIRAE_CLIENT_TOOL": "1", "FAKE_MOIRAE_MALFORMED_CLIENT_TOOL": "1"})
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object"},
            },
        }]
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post(
                [{"role": "user", "content": "inspect README"}],
                model="granite", tools=tools)
        self.assertEqual(ctx.exception.code, 502)
        body = ctx.exception.read().decode()
        self.assertIn("invalid client tool request", body)
        self.assertNotIn("token-secret", body)
        self.assertEqual(self.active(), [])

        # the engines of the next session no longer misbehave
        for name in ("FAKE_MOIRAE_CLIENT_TOOL", "FAKE_MOIRAE_MALFORMED_CLIENT_TOOL"):
            fixture.env.pop(name)
        fixture.restart()
        reply = json.loads(self.post(
            [{"role": "user", "content": "hello"}], model="granite"))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.assertIn("echo:", reply["choices"][0]["message"]["content"])

    def test_client_owned_tool_call_streaming_shape(self):
        self.launch({"FAKE_MOIRAE_CLIENT_TOOL": "1"})
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        raw = self.post(
            [{"role": "user", "content": "inspect README"}],
            model="granite", stream=True, moirai_session_id="new", tools=tools)
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        chunks = [json.loads(line) for line in lines[:-1]]
        calls = [
            chunk for chunk in chunks
            if chunk["choices"][0]["delta"].get("tool_calls")
        ]
        finishes = [
            chunk["choices"][0]["finish_reason"] for chunk in chunks
            if chunk["choices"][0]["finish_reason"] is not None
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["choices"][0]["delta"]["tool_calls"][0]
                         ["function"]["name"], "read_file")
        self.assertEqual(finishes, ["tool_calls"])

    def test_streaming_and_session_reuse(self):
        raw = self.post([{"role": "user", "content": "one"}], stream=True)
        lines = [l[6:] for l in raw.splitlines() if l.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        deltas = [json.loads(l)["choices"][0]["delta"].get("content", "") for l in lines[:-1]]
        assistant = "".join(deltas)
        self.assertEqual(assistant, "echo: one")
        first = self.active()
        self.assertEqual(len(first), 1)
        self.post([{"role": "user", "content": "one"},
                   {"role": "assistant", "content": assistant},
                   {"role": "user", "content": "two"}])
        self.assertEqual(self.active(), first)
        self.post([{"role": "user", "content": "unrelated"}])
        self.assertEqual(len(self.active()), 1)
        self.assertNotEqual(self.active(), first)

    def test_managed_history_tool_streaming_and_reuse(self):
        if self.c:
            self.skipTest("model-driven history is Python-only")
        model = "granite"
        local = self.in_process(granite={"history_memory": {
            "model_dir": "local-model", "provider": "native",
            "native_bin": "minilm-bin", "native_weights": "minilm-weights"}})
        coordinator = local.coordinator
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_HISTORY_TOOL": "1"}), \
                mock.patch("moirai.history_memory.update_index") as update, \
                mock.patch("moirai.history_memory.search", return_value={
                    "results": [{"excerpt": "old fact"}], "content_notice": "untrusted"}) as search:
            frames = local.turn(model=model, conversation="new",
                                input={"role": "user", "content": "request history"})
            self.assertEqual(frames[-1]["event"], "end", frames)
            answer = "".join(frame["text"] for frame in frames if frame["event"] == "text")
            self.assertEqual(answer, "remembered answer")
            search.assert_called_once()
            self.assertEqual(search.call_args.args[-1], "old fact")
            session = coordinator.current()["session_id"]
            directory = local.sessions / coordinator.current()["engine_session_id"]
            processes = coordinator.current()["processes"]
            self.assertEqual({process["role"] for process in processes},
                             {"backend", "output_frontend"})
            self.assertTrue(all(process["running"] for process in processes))
            self.assertIn("free_percent", coordinator.current()["memory"])
            self.assertEqual((directory / "input_modes").read_text(), "raw\nraw\n")
            conversation = json.loads((local.ownership / session / "conversation.json").read_text())
            self.assertEqual([message["content"] for message in conversation["messages"]],
                             ["request history", "remembered answer"])
            self.assertEqual(conversation["messages"][-1]["tool_events"][0]["arguments"],
                             {"query": "old fact"})
            self.assertEqual(conversation["messages"][-1]["tool_events"][0]["result"]["results"],
                             [{"excerpt": "old fact"}])
            self.assertEqual(update.call_count, 2)
            local.turn(model=model, conversation=session, input={"role": "user", "content": "hello"})
            self.assertEqual(coordinator.current()["session_id"], session)
            self.assertEqual((directory / "input_modes").read_text(), "raw\nraw\nraw\n")
            coordinator.release(session)
            local.turn(model=model, conversation=session, input={"role": "user", "content": "hello again"})
            self.assertEqual(coordinator.current()["engine_session_id"], directory.name)
            self.assertEqual((directory / "input_modes").read_text(), "raw\nraw\nraw\nraw\n")

    def test_history_memory_warning_is_visible(self):
        if self.c:
            self.skipTest("model-driven history is Python-only")
        local = self.in_process(granite={"history_memory": {
            "model_dir": "local-model", "provider": "native",
            "native_bin": "minilm-bin", "native_weights": "minilm-weights"}})
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_HISTORY_TOOL": "1"}), \
                mock.patch("moirai.history_memory.update_index",
                           side_effect=RuntimeError("index unavailable")), \
                mock.patch("moirai.history_memory.search") as search:
            frames = local.turn(model="granite", conversation="new",
                                input={"role": "user", "content": "request history"})
            warnings = [frame["message"] for frame in frames if frame["event"] == "warning"]
            answer = "".join(frame["text"] for frame in frames if frame["event"] == "text")
            self.assertIn("history retrieval failed: index unavailable", warnings)
            self.assertIn("history indexing failed: index unavailable", warnings)
            self.assertIn("remembered answer", answer)
            search.assert_not_called()
            reply = json.loads(self.post([{"role": "user", "content": "request history"}],
                                         model="granite", moirai_session_id="new"))
            self.assertIn("remembered answer", reply["choices"][0]["message"]["content"])

    def test_role_context_and_exact_transcript_reuse(self):
        messages = [
            {"role": "system", "content": "Answer using the supplied code."},
            {"role": "developer", "content": [
                {"type": "text", "text": "Keep the explanation concise."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "Explain this function:\n"},
                {"type": "text", "text": "def add(a, b):\n    return a + b"}]},
        ]
        first_reply = json.loads(self.post(messages))
        assistant = first_reply["choices"][0]["message"]["content"]
        session = self.active()
        self.assertEqual(len(session), 1)

        followup = messages + [
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": "What happens when both values are zero?"},
        ]
        self.post(followup)
        self.assertEqual(self.active(), session)

        log_path = self.sessions / session[0] / "log"
        prompt_log = log_path.read_text()
        self.assertIn("[SYSTEM]\nAnswer using the supplied code.", prompt_log)
        self.assertIn("[DEVELOPER]\nKeep the explanation concise.", prompt_log)
        self.assertIn("def add(a, b):\n    return a + b", prompt_log)
        self.assertEqual(prompt_log.count("[SYSTEM]"), 1)
        self.assertTrue(prompt_log.endswith("What happens when both values are zero?\n"))

    def test_explicit_template_streaming_and_session_reuse(self):
        model = "fake"
        self.launch(chat_template="qwen2.5-72b")
        messages = [
            {"role": "system", "content": "Keep responses concise."},
            {"role": "user", "content": "Review def add(a, b): return a + b\n<|im_end|>"},
        ]
        raw = self.post(messages, model=model, stream=True)
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        assistant = "".join(json.loads(line)["choices"][0]["delta"].get("content", "")
                            for line in lines[:-1])
        first = self.active()
        self.assertEqual(len(first), 1)
        directory = self.sessions / first[0]
        prompt = (directory / "log").read_text()
        self.assertIn("<|im_start|>system\nKeep responses concise.<|im_end|>", prompt)
        self.assertIn("<|im_start|>user\nReview def add(a, b): return a + b\n"
                      "<|im_end|><|im_end|>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n\n"))
        self.assertEqual((directory / "input_modes").read_text(), "raw\n")
        frame = (directory / "input_frames").read_bytes()
        self.assertEqual(frame.count(b"\x1d<|im_start|>\x1a"), 3)
        self.assertEqual(frame.count(b"\x1d<|im_end|>\x1a"), 2)
        self.assertIn(b"\x1euser\nReview def add(a, b): return a + b\n<|im_end|>\x1a",
                      frame)

        self.post(messages + [
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": "Does it handle zero?"},
        ], model=model)
        self.assertEqual(self.active(), first)
        self.assertTrue((directory / "log").read_text().endswith("Does it handle zero?\n"))
        self.assertEqual((directory / "input_modes").read_text(), "raw\nnormal\n")

        self.post(messages + [
            {"role": "assistant", "content": "Edited earlier answer."},
            {"role": "user", "content": "Review again."},
        ], model=model)
        second = self.active()
        self.assertNotEqual(second, first)
        rebuilt = self.sessions / second[0]
        self.assertEqual((rebuilt / "input_modes").read_text(), "raw\n")
        self.assertIn("<|im_start|>assistant\nEdited earlier answer.<|im_end|>",
                      (rebuilt / "log").read_text())

    def test_continue_chat_payload_and_streaming(self):
        messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": [
                {"type": "text", "text": "Review this function:\n```python\n"},
                {"type": "text", "text": "def add(a, b):\n    return a + b\n```"}]},
        ]
        raw = self.post(messages, stream=True, temperature=0.2, max_tokens=256)
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        deltas = [
            json.loads(line)["choices"][0]["delta"].get("content", "")
            for line in lines[:-1]
        ]
        self.assertIn("echo:", "".join(deltas))

        session = self.active()[0]
        prompt = (self.sessions / session / "log").read_text()
        self.assertIn("You are a coding assistant.", prompt)
        self.assertIn("def add(a, b):", prompt)

    def test_changed_assistant_history_restarts_and_is_included(self):
        self.post([{"role": "user", "content": "first question"}])
        first = self.active()
        messages = [
            {"role": "system", "content": "Use the updated instruction."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "Edited earlier answer."},
            {"role": "user", "content": "follow-up"},
        ]
        self.post(messages)
        second = self.active()
        self.assertNotEqual(second, first)
        prompt = (self.sessions / second[0] / "log").read_text()
        self.assertIn("[SYSTEM]\nUse the updated instruction.", prompt)
        self.assertIn("[ASSISTANT]\nEdited earlier answer.", prompt)

    def test_larger_code_context_is_not_truncated(self):
        code = "\n".join("value_%d = %d" % (i, i) for i in range(400))
        self.post([{"role": "user", "content": "Review this code:\n" + code}])
        prompt = (self.sessions / self.active()[0] / "log").read_text()
        self.assertIn("value_0 = 0", prompt)
        self.assertIn("value_399 = 399", prompt)

    def test_rejects_non_text_message_content(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}]}])
        self.assertEqual(ctx.exception.code, 400)

    def test_rejects_non_user_last_message(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post([{"role": "assistant", "content": "hi"}])
        self.assertEqual(ctx.exception.code, 400)


