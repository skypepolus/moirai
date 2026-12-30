"""The chat client (moirai/chat.py) against both gateways over their native socket, with the fake engine."""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from moirai import chat
from moirai.native_client import NativeClient
from tests.test_parity import GatewayFixture

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATIONS = ("python", "c")


def open_fixture(implementation, env=None):
    return GatewayFixture(implementation, env)


def where(fixture):
    """The options that point the chat at the fixture's gateway."""
    return ["--socket", fixture.socket]


def run_chat(fixture, lines, *args, env=None):
    """The command line client, fed `lines` on standard input: (exit code, standard output, standard error)."""
    environment = dict(os.environ)
    if hasattr(fixture, "root"):
        environment["MOIRAI_PATH"] = str(fixture.root / "chat-client")
    environment.update(env or {})
    done = subprocess.run(
        [sys.executable, "-m", "moirai.chat", *where(fixture), "--model", "fake", *args],
        input="".join(line + "\n" for line in lines), capture_output=True, text=True, cwd=ROOT, timeout=60,
        env=environment)
    return done.returncode, done.stdout, done.stderr


def conversations(fixture):
    return fixture.native("conversation.list")["conversations"]


def roles_of(fixture, session_id):
    return [m["role"] for m in fixture.native("conversation.get", id=session_id)["messages"]]


class ClientTests(unittest.TestCase):
    def each(self, scenario):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = open_fixture(implementation)
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    def test_a_conversation_is_kept_by_the_gateway_and_released_on_quit(self):
        def scenario(fixture):
            code, out, err = run_chat(fixture, ["hello", "again", "/title My chat", "/history 2", "/quit"])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("echo: hello", out)
            self.assertIn("title set", out)
            self.assertIn("model> echo: again", out)
            [item] = conversations(fixture)
            self.assertEqual((item["title"], item["messages"], item["active"]), ("My chat", 4, False))
            # The second message went to the same conversation as one new user message (the fake echoes the prompt).
            self.assertEqual(roles_of(fixture, item["id"]), ["user", "assistant", "user", "assistant"])
        self.each(scenario)

    def test_resume_shows_the_history_and_goes_on(self):
        def scenario(fixture):
            run_chat(fixture, ["first question", "/quit"])
            [item] = conversations(fixture)
            code, out, err = run_chat(fixture, ["second question", "/quit"], "--resume", item["id"][:6].lower())
            self.assertEqual((code, err), (0, ""))
            self.assertIn("you> first question", out)
            self.assertIn("model> echo: first question", out)
            self.assertIn("second question", out)    # the reply; a gateway that replays the conversation echoes all of it
            [again] = conversations(fixture)
            self.assertEqual((again["id"], again["messages"]), (item["id"], 4))
            code, out, _ = run_chat(fixture, ["/quit"], "--last")
            self.assertIn("conversation %s" % item["id"], out)
        self.each(scenario)

    def test_fork_switches_to_an_independent_conversation_and_workspace(self):
        def scenario(fixture):
            with tempfile.TemporaryDirectory() as directory:
                state = Path(directory) / "client"
                workspace = Path(directory) / "workspace"
                workspace.mkdir()
                code, out, err = run_chat(
                    fixture, ["hello", "/fork", "continued", "/quit"],
                    "--model", "qwen", "--workspace", str(workspace),
                    env={"MOIRAI_PATH": str(state)})
                self.assertEqual((code, err), (0, ""))
                items = conversations(fixture)
                source = next(item for item in items if item["messages"] == 2)
                child = next(item for item in items if item["messages"] == 4)
                self.assertNotEqual(source["id"], child["id"])
                self.assertIn("conversation %s (replay fallback)" % child["id"], out)
                self.assertIn("echo:", out)
                preference = state / "chat" / "workspaces" / (child["id"] + ".json")
                self.assertTrue(preference.is_file())
                self.assertEqual(
                    json.loads(preference.read_text())["workspace"],
                    str(workspace.resolve()))
                self.assertEqual(
                    roles_of(fixture, source["id"]),
                    ["user", "assistant"])
                self.assertEqual(
                    roles_of(fixture, child["id"]),
                    ["user", "assistant", "user", "assistant"])
                self.assertEqual(
                    list((fixture.root / "ownership").glob(".fork-*")), [])
                self.assertEqual(
                    list((fixture.root / "sessions").glob(".fork-*")), [])
        self.each(scenario)

    def test_fork_works_immediately_after_resume_before_a_new_turn(self):
        def scenario(fixture):
            first = run_chat(
                fixture, ["source", "/quit"], "--model", "qwen")
            self.assertEqual(first[0], 0)
            [source] = conversations(fixture)
            code, out, err = run_chat(
                fixture, ["/resume %s" % source["id"], "/fork",
                          "branch", "/quit"], "--model", "qwen")
            self.assertEqual((code, err), (0, ""))
            current = conversations(fixture)
            child = next(item for item in current
                         if item["messages"] == 4)
            self.assertIn(
                "conversation %s (replay fallback)" % child["id"], out)
            self.assertEqual(
                roles_of(fixture, source["id"]),
                ["user", "assistant"])
            self.assertEqual(
                roles_of(fixture, child["id"]),
                ["user", "assistant", "user", "assistant"])
        self.each(scenario)

    def test_chat_shows_engine_replay_progress(self):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = open_fixture(
                    implementation, {"FAKE_MOIRAE_REPLAY_PROGRESS": "1"})
                try:
                    code, out, err = run_chat(
                        fixture, ["hello", "/quit"])
                    self.assertEqual((code, err), (0, ""))
                    self.assertIn(
                        "replaying 2,048/8,192 tokens (25.0%)", out)
                    self.assertIn(
                        "replaying 8,192/8,192 tokens (100.0%)", out)
                finally:
                    fixture.close()

    def test_resume_restores_workspace_and_the_relative_current_directory(self):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = open_fixture(implementation)
                try:
                    with tempfile.TemporaryDirectory() as directory:
                        state = Path(directory) / "client"
                        workspace = Path(directory) / "workspace"
                        workspace.mkdir()
                        (workspace / "note.txt").write_text("from the remembered workspace")
                        environment = {"MOIRAI_PATH": str(state)}
                        code, out, err = run_chat(
                            fixture, ["first", "/quit"], "--model", "qwen",
                            "--workspace", str(workspace), "--read-only", env=environment)
                        self.assertEqual((code, err), (0, ""))
                        [conversation] = conversations(fixture)
                        preference = state / "chat" / "workspaces" / (conversation["id"] + ".json")
                        record = json.loads(preference.read_text())
                        self.assertEqual(record, {
                            "version": 1, "workspace": str(workspace.resolve()), "read_only": True})
                        self.assertEqual(preference.stat().st_mode & 0o777, 0o600)
                        self.assertEqual(preference.parent.stat().st_mode & 0o777, 0o700)
                        code, out, err = run_chat(
                            fixture, ["/resume %s" % conversation["id"][:6].lower(),
                                      "/file note.txt", "/tools", "second", "/quit"],
                            "--model", "qwen", env=environment)
                        self.assertEqual((code, err), (0, ""))
                        canonical = workspace.resolve()
                        self.assertIn("restored workspace %s" % canonical, out)
                        self.assertIn("workspace %s" % canonical, out)
                        self.assertNotIn("edit_file", out)
                        self.assertIn("[File: note.txt]\nfrom the remembered workspace", out)
                        [engine] = [path for path in (fixture.root / "sessions").iterdir()
                                    if (path / "input_frames").exists()]
                        self.assertEqual((engine / "input_frames").read_bytes().count(b"# Tools"), 1)
                finally:
                    fixture.close()

    def test_resume_reports_a_missing_workspace_and_no_workspace_can_clear_it(self):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = open_fixture(implementation)
                try:
                    with tempfile.TemporaryDirectory() as directory:
                        state = Path(directory) / "client"
                        workspace = Path(directory) / "workspace"
                        workspace.mkdir()
                        environment = {"MOIRAI_PATH": str(state)}
                        run_chat(fixture, ["first", "/quit"], "--model", "qwen",
                                 "--workspace", str(workspace), env=environment)
                        [conversation] = conversations(fixture)
                        preference = state / "chat" / "workspaces" / (conversation["id"] + ".json")
                        canonical = workspace.resolve()
                        workspace.rmdir()
                        code, out, err = run_chat(
                            fixture, ["/tools", "/quit"], "--model", "qwen",
                            "--resume", conversation["id"], env=environment)
                        self.assertEqual((code, err), (0, ""))
                        self.assertIn("saved workspace %s could not be restored" % canonical, out)
                        self.assertIn("no tools", out)
                        code, out, err = run_chat(
                            fixture, ["/tools", "/quit"], "--model", "qwen",
                            "--resume", conversation["id"], "--no-workspace", env=environment)
                        self.assertEqual((code, err), (0, ""))
                        self.assertIn("no tools", out)
                        self.assertFalse(preference.exists())
                finally:
                    fixture.close()

    def test_list_and_the_commands(self):
        def scenario(fixture):
            run_chat(fixture, ["one", "/quit"])
            code, out, _ = run_chat(fixture, [], "--list")
            self.assertEqual(code, 0)
            self.assertIn("1 msg" if False else "2 msg", out)
            code, out, _ = run_chat(fixture, ["/help", "/model", "/model nothing", "/frob", "/new", "/title x", "/quit"])
            self.assertIn("/resume ID", out)
            self.assertIn("/fork", out)
            self.assertIn("fake  (current)", out)
            self.assertIn("! the gateway has no model nothing", out)
            self.assertIn("unknown command", out)
            self.assertIn("send a message first", out)
        self.each(scenario)

    def test_a_message_that_begins_with_a_slash_and_an_unreachable_gateway(self):
        def scenario(fixture):
            code, out, _ = run_chat(fixture, ["//not a command", "/quit"])
            self.assertIn("echo: /not a command", out)
        self.each(scenario)
        with tempfile.TemporaryDirectory(prefix="mn-", dir="/tmp") as nowhere:
            done = subprocess.run([sys.executable, "-m", "moirai.chat", "--socket", nowhere + "/s", "--list"],
                                  capture_output=True, text=True, cwd=ROOT, timeout=60)
        self.assertEqual(done.returncode, 1)
        self.assertIn("cannot reach the gateway", done.stderr)

    def test_compaction_reasoning_events_are_displayed_only_when_requested(self):
        output = io.StringIO()
        client = chat.Chat(object(), out=output)
        event = {
            "type": "reasoning", "purpose": "compaction",
            "conversation": "ABCDEF0123456789", "model": "qwen",
            "text": "Check the verified goal.",
        }
        client._event("reasoning", event)
        client._event("compaction_progress", {
            "type": "compaction_progress", "purpose": "compaction",
            "conversation": event["conversation"], "phase": "starting",
            "mode": "session", "part": 1, "parts": 1, "seconds": 1.0,
        })
        shown = output.getvalue()
        self.assertIn("compacting: reasoning", shown)
        self.assertIn("Check the verified goal.", shown)
        self.assertTrue(shown.endswith("\n"), repr(shown))

        summary = io.StringIO()
        client = chat.Chat(object(), out=summary)
        client._event("text", dict(event, text="Verified summary."))
        client._event("compaction_progress", {
            "type": "compaction_progress", "phase": "done",
            "mode": "session", "part": 1, "parts": 1, "seconds": 1.0,
        })
        self.assertIn("compacting: summary", summary.getvalue())
        self.assertIn("Verified summary.", summary.getvalue())

        hidden = io.StringIO()
        client = chat.Chat(object(), out=hidden)
        client.show_reasoning = False
        client._event("reasoning", event)
        self.assertEqual(hidden.getvalue(), "")

        event_only_off = io.StringIO()
        client = chat.Chat(object(), out=event_only_off)
        client.show_events = False
        client._event("reasoning", event)
        client._event("compaction_progress", {
            "type": "compaction_progress", "phase": "done",
            "mode": "session", "part": 1, "parts": 1, "seconds": 1.0,
        })
        self.assertIn("Check the verified goal.", event_only_off.getvalue())
        self.assertTrue(event_only_off.getvalue().endswith("\n"))

    def test_an_open_conversation_of_another_client_is_refused_not_retried(self):
        def scenario(fixture):
            other = fixture.run({"messages": [{"role": "user", "content": "other"}], "moirai_session_id": "new"})
            code, out, err = run_chat(fixture, ["hello", "/quit"])
            self.assertIn("! release the active", out)    # refused, not retried
            fixture.release(other["body"]["moirai_session_id"])
        self.each(scenario)

    def test_file_attachments_and_multiline_paste(self):
        def scenario(fixture):
            path = Path(fixture.root) / "note.txt"
            path.write_text("file text")
            code, out, _ = run_chat(fixture, ["/file %s" % path, "about the file", "/paste", "line one", "line two", ".", "/quit"])
            self.assertIn("[File: %s]" % path, out)
            self.assertIn("file text", out)
            self.assertIn("line one\nline two", out)
        self.each(scenario)


class ToolTests(unittest.TestCase):
    """The model's tools run in the client's workspace: the gateway only ever sees the calls and their results."""

    def each(self, calls, scenario, env=None):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = open_fixture(implementation, dict(env or {}, FAKE_MOIRAE_QWEN_CALLS=json.dumps(calls)))
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        scenario(fixture, Path(workspace).resolve())
                finally:
                    fixture.close()

    def roles(self, fixture):
        [item] = conversations(fixture)
        return roles_of(fixture, item["id"])

    def test_the_model_reads_a_file_of_the_workspace_and_answers_from_it(self):
        def scenario(fixture, workspace):
            (workspace / "note.txt").write_text("the secret is 42\n")
            code, out, err = run_chat(fixture, ["what is in note.txt?", "/quit"], "--model", "qwen",
                                      "--workspace", str(workspace))
            self.assertEqual((code, err), (0, ""))
            self.assertIn("[read_file ", out)
            self.assertIn("the secret is 42", out)    # shown from the result, and echoed back by the fake model
            self.assertEqual(self.roles(fixture), ["user", "assistant", "tool_calls", "tool", "assistant"])
        self.each(["<function=read_file>\n<parameter=path>\nnote.txt\n</parameter>\n</function>"], scenario)

    def test_an_edit_needs_approval_and_without_a_terminal_it_is_refused(self):
        call = ("<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n<parameter=old_text>\nold\n</parameter>\n"
                "<parameter=new_text>\nnew\n</parameter>\n</function>")

        def scenario(fixture, workspace):
            (workspace / "f.txt").write_text("old\n")
            code, out, err = run_chat(fixture, ["change it", "/quit"], "--model", "qwen", "--workspace", str(workspace))
            self.assertEqual(code, 0, err)
            self.assertIn("[edit f.txt]", out)
            self.assertIn("[not approved]", out)
            self.assertEqual((workspace / "f.txt").read_text(), "old\n")
            self.assertIn("did not approve", out)    # the model was told, and the fake echoes it back
        self.each([call], scenario)

    def test_an_approved_edit_and_command_run_in_the_workspace(self):
        calls = ["<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n<parameter=old_text>\nold\n</parameter>\n"
                 "<parameter=new_text>\nnew\n</parameter>\n</function>",
                 "<function=run_command>\n<parameter=command>\ncat f.txt\n</parameter>\n</function>"]

        def scenario(fixture, workspace):
            (workspace / "f.txt").write_text("old\n")
            code, out, err = run_chat(fixture, ["change it", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--yes")
            self.assertEqual(code, 0, err)
            self.assertEqual((workspace / "f.txt").read_text(), "new\n")
            self.assertIn("exit code 0", out)
            self.assertEqual(self.roles(fixture), ["user", "assistant", "tool_calls", "tool", "tool", "assistant"])
        self.each(calls, scenario)

    SUSPENDING = ("<function=run_command>\n<parameter=command>\necho built\n</parameter>\n"
                  "<parameter=suspend>\ntrue\n</parameter>\n</function>")

    def test_the_model_can_have_itself_stopped_while_a_long_command_runs_under_memory_pressure(self):
        def scenario(fixture, workspace):
            code, out, err = run_chat(fixture, ["build it", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--yes")
            self.assertEqual(code, 0, err)
            self.assertIn("the gateway stopped the model while this runs", out)
            self.assertIn("starts it again with this result", out)    # the model was told, and the fake echoes it
            self.assertIn("built", out)
            self.assertEqual(self.roles(fixture), ["user", "assistant", "tool_calls", "tool", "assistant"])
        self.each([self.SUSPENDING], scenario, env={"MOIRAI_LIFECYCLE_FORCE_PRESSURE": "1"})

    def test_it_is_not_stopped_without_memory_pressure_or_when_the_client_says_never(self):
        def scenario(fixture, workspace):
            code, out, err = run_chat(fixture, ["build it", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--yes")
            self.assertIn("suspend declined: memory is not short (60% free)", out)
            code, out, err = run_chat(fixture, ["build it", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--yes", "--suspend", "never")
            self.assertIn("does not suspend the model", out)
            self.assertNotIn("the gateway stopped the model", out)
        self.each([self.SUSPENDING], scenario, env={"MOIRAI_LIFECYCLE_FORCE_PRESSURE": "0"})

    def test_a_short_command_is_not_worth_it_and_asking_without_a_terminal_declines(self):
        short = self.SUSPENDING.replace("<parameter=suspend>", "<parameter=timeout>\n10\n</parameter>\n<parameter=suspend>")

        def scenario(fixture, workspace):
            code, out, err = run_chat(fixture, ["build it", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--yes")
            self.assertIn("under 30 s is not worth", out)
        self.each([short], scenario, env={"MOIRAI_LIFECYCLE_FORCE_PRESSURE": "1"})

        def ask(fixture, workspace):
            code, out, err = run_chat(fixture, ["build it", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--yes", "--suspend", "ask")
            self.assertIn("suspend declined: the user did not agree", out)
        self.each([self.SUSPENDING], ask, env={"MOIRAI_LIFECYCLE_FORCE_PRESSURE": "1"})

    def test_at_a_terminal_the_user_can_have_the_model_stopped_for_a_command_it_did_not_ask_about(self):
        import pty

        def scenario(fixture, workspace):
            master, slave = pty.openpty()
            try:
                os.write(master, b"build it\ns\n/quit\n")    # the message, the answer at the prompt, then quit
                done = subprocess.run(
                    [sys.executable, "-m", "moirai.chat", *where(fixture), "--model", "qwen", "--workspace",
                     str(workspace)], stdin=slave, capture_output=True, text=True, cwd=ROOT, timeout=60)
            finally:
                os.close(master)
                os.close(slave)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("[s]uspend the model meanwhile", done.stdout)
            self.assertIn("the gateway stopped the model while this runs", done.stdout)
            self.assertIn("built", done.stdout)
        plain = "<function=run_command>\n<parameter=command>\necho built\n</parameter>\n</function>"
        self.each([plain], scenario, env={"MOIRAI_LIFECYCLE_FORCE_PRESSURE": "0"})

    def test_a_granite_model_gets_the_tools_too(self):
        def scenario(fixture, workspace):
            (workspace / "README.md").write_text("the secret is 42\n")
            code, out, err = run_chat(fixture, ["what is in README.md?", "/quit"], "--model", "granite",
                                      "--workspace", str(workspace))
            self.assertEqual((code, err), (0, ""))
            self.assertIn("[read_file ", out)
            self.assertIn("the secret is 42", out)
            self.assertEqual(self.roles(fixture), ["user", "assistant", "tool_calls", "tool", "assistant"])
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = open_fixture(implementation, {"FAKE_MOIRAE_CLIENT_TOOL": "1"})
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        scenario(fixture, Path(workspace).resolve())
                finally:
                    fixture.close()

    EDIT = ("<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n<parameter=old_text>\nold\n</parameter>\n"
            "<parameter=new_text>\nnew\n</parameter>\n</function>")

    @staticmethod
    def answering(fixture, decision, seen):
        """A thread that answers the first question the gateway is asked, as the dashboard would."""
        def run():
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                pending = fixture.native("approval.list")["approvals"]
                if pending:
                    seen.append(pending[0])
                    fixture.native("approval.decide", id=pending[0]["id"], decision=decision, by="dashboard")
                    return
                time.sleep(0.1)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def test_the_dashboard_can_answer_the_question_whether_a_tool_may_run(self):
        for decision, applied in (("approve", "new\n"), ("deny", "old\n")):
            def scenario(fixture, workspace, decision=decision, applied=applied):
                (workspace / "f.txt").write_text("old\n")
                seen = []
                thread = self.answering(fixture, decision, seen)
                code, out, err = run_chat(fixture, ["change it", "/quit"], "--model", "qwen", "--workspace",
                                          str(workspace), "--approvals", "gateway")    # no terminal: only the gateway can
                thread.join(10)
                self.assertEqual(code, 0, err)
                self.assertEqual((workspace / "f.txt").read_text(), applied)
                self.assertEqual((seen[0]["tool"], seen[0]["summary"], seen[0]["can_suspend"]),
                                 ("edit_file", "edit f.txt", False))
                self.assertIn("-old", seen[0]["detail"])    # the dashboard sees the change
                self.assertIn("waiting for an answer from the dashboard", out)
                if decision == "deny":
                    self.assertIn("[not approved]", out)
            self.each([self.EDIT], scenario)

    def test_the_dashboard_can_approve_a_command_and_have_the_model_stopped_meanwhile(self):
        command = "<function=run_command>\n<parameter=command>\necho built\n</parameter>\n</function>"

        def scenario(fixture, workspace):
            seen = []
            thread = self.answering(fixture, "suspend", seen)
            code, out, err = run_chat(fixture, ["build it", "/quit"], "--model", "qwen", "--workspace",
                                      str(workspace), "--approvals", "gateway")
            thread.join(10)
            self.assertEqual(code, 0, err)
            self.assertTrue(seen[0]["can_suspend"])
            self.assertIn("the gateway stopped the model while this runs", out)
            self.assertIn("built", out)
        self.each([command], scenario)

    def test_with_both_the_first_answer_wins(self):
        import pty

        def at_a_terminal(fixture, workspace, typed):
            master, slave = pty.openpty()
            try:
                if typed:
                    os.write(master, b"change it\ny\n/quit\n")
                else:
                    os.write(master, b"change it\n")
                process = subprocess.Popen(
                    [sys.executable, "-m", "moirai.chat", *where(fixture), "--model", "qwen", "--workspace",
                     str(workspace), "--approvals", "both"], stdin=slave, stdout=subprocess.PIPE, text=True, cwd=ROOT)
                seen, head = [], ""
                if not typed:
                    self.answering(fixture, "approve", seen).join(30)
                    deadline = time.monotonic() + 30
                    while "answered in the dashboard" not in head and time.monotonic() < deadline:
                        head += process.stdout.readline()    # what the client says once it has seen the answer
                    os.write(master, b"/quit\n")    # typed only now: an earlier line would answer the question
                out, _ = process.communicate(timeout=60)
                return process.returncode, head + out, seen
            finally:
                os.close(master)
                os.close(slave)

        def scenario(fixture, workspace):
            (workspace / "f.txt").write_text("old\n")
            code, out, _ = at_a_terminal(fixture, workspace, typed=True)    # the terminal answers
            self.assertEqual(code, 0)
            self.assertEqual((workspace / "f.txt").read_text(), "new\n")
            self.assertIn("approve? [y]es", out)
            (workspace / "f.txt").write_text("old\n")
            code, out, seen = at_a_terminal(fixture, workspace, typed=False)    # the dashboard answers first
            self.assertEqual(code, 0)
            self.assertEqual((workspace / "f.txt").read_text(), "new\n")
            self.assertIn("answered in the dashboard: approved", out)
        self.each([self.EDIT], scenario)

    def test_the_model_can_read_the_memory_of_the_gateways_machine(self):
        def scenario(fixture, workspace):
            code, out, err = run_chat(fixture, ["how is memory?", "/quit"], "--model", "qwen",
                                      "--workspace", str(workspace))
            self.assertEqual(code, 0, err)
            self.assertIn("gateway memory: 3% free (critical)", out)
        self.each(["<function=memory_status>\n</function>"], scenario, env={"MOIRAI_LIFECYCLE_FORCE_PRESSURE": "1"})

    def test_read_only_offers_nothing_that_writes_and_no_workspace_means_no_tools(self):
        call = "<function=read_file>\n<parameter=path>\nnote.txt\n</parameter>\n</function>"

        def scenario(fixture, workspace):
            code, out, err = run_chat(fixture, ["/tools", "/quit"], "--model", "qwen")
            self.assertIn("no tools", out)
            code, out, err = run_chat(fixture, ["/tools", "/quit"], "--model", "qwen", "--workspace", str(workspace),
                                      "--read-only")
            self.assertIn("tools: memory_status, read_file, search", out)
            code, out, err = run_chat(fixture, ["/tools", "/quit"], "--workspace", str(workspace))    # the fake model
            self.assertIn("does not take them", out)
        self.each([call], scenario)


class InstalledLauncherTests(unittest.TestCase):
    """`make install-client`: the moirai-chat command, run from anywhere, through a symbolic link, against a gateway."""

    def test_the_installed_command_chats_from_any_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            prefix, elsewhere = Path(temp) / "prefix", Path(temp) / "elsewhere"
            subprocess.run(["make", "install-client", "PREFIX=%s" % prefix], cwd=ROOT, check=True, capture_output=True)
            (elsewhere / "moirai_chat").mkdir(parents=True)    # a directory of the user's must not shadow the client
            (elsewhere / "moirai_chat" / "chat.py").write_text("raise SystemExit('the wrong client')")
            link = elsewhere / "mc"
            link.symlink_to(prefix / "bin" / "moirai-chat")
            for implementation in IMPLEMENTATIONS:
                with self.subTest(implementation=implementation):
                    fixture = open_fixture(implementation)
                    try:
                        done = subprocess.run([str(link), *where(fixture), "--model", "fake"],
                                              input="hello\n/quit\n", capture_output=True, text=True,
                                              cwd=elsewhere, timeout=60)
                        self.assertEqual((done.returncode, done.stderr), (0, ""))
                        self.assertIn("echo: hello", done.stdout)
                    finally:
                        fixture.close()
            subprocess.run(["make", "uninstall", "PREFIX=%s" % prefix], cwd=ROOT, check=True, capture_output=True)
            self.assertFalse((prefix / "bin" / "moirai-chat").exists())
            self.assertFalse((prefix / "lib" / "moirai-chat").exists())


class UnitTests(unittest.TestCase):
    def test_tool_validation_retracts_an_uncommitted_noninteractive_answer_prefix(self):
        from unittest import mock

        out = io.StringIO()
        out.isatty = lambda: False
        client = mock.Mock()
        client.send.return_value = [
            ("text", "provisional preface"),
            ("retract", "text"),
            ("text", "repaired answer"),
            ("finish", "stop"),
        ]
        view = chat.Chat(client, out=out)
        view.workspace = mock.Mock()
        view.workspace.tools.return_value = []
        with mock.patch.object(view, "tools_on", return_value=True):
            view._stream("question", None)
        self.assertEqual(out.getvalue(), "repaired answer\n")

    def test_terminal_rewrites_long_replay_progress_and_finishes_before_reply(self):
        from unittest import mock
        out = io.StringIO()
        out.isatty = lambda: True
        client = mock.Mock()
        client.send.return_value = [
            ("progress", {"kind": "replay", "current": n, "total": 330220})
            for n in (0, 330219, 330220)
        ] + [("text", "answer")]
        chat.Chat(client, out=out)._stream("question", None)
        display = out.getvalue()
        self.assertEqual(display.count("\r"), 2)
        self.assertIn("99.999%", display)
        self.assertIn("100.000%)]\nanswer", display)

    def test_fork_has_room_for_gateway_shutdown_and_queueing(self):
        from unittest import mock
        client = NativeClient("/nowhere")
        with mock.patch.object(
                client.gateway, "unary",
                return_value={"ok": True, "conversation_id": "ABC"}
        ) as unary:
            self.assertEqual(
                client.fork("0123456789ABCDEF"),
                {"conversation_id": "ABC"})
        unary.assert_called_once_with(
            {"op": "conversation.fork", "id": "0123456789ABCDEF"},
            timeout=1300)

    def test_the_client_is_chosen_by_the_option_the_environment_and_the_default_socket(self):
        import argparse
        from unittest import mock
        with tempfile.TemporaryDirectory() as suite, tempfile.TemporaryDirectory() as ignored:
            default = Path(suite) / ".moirai" / "run" / "moirai.sock"
            ignored_socket = Path(ignored) / ".moirai" / "run" / "moirai.sock"
            env = {"MYTH_OF_ER_HOME": ignored, "HOME": suite}

            def pick(socket=None, home=None, **more):
                with mock.patch.dict(os.environ, dict(env, **more)):
                    for name in ("MOIRAI_PATH", "MOIRAI_SOCKET"):
                        if name not in more:
                            os.environ.pop(name, None)
                    return chat.choose_client(argparse.Namespace(socket=socket, home=home))

            default.parent.mkdir(parents=True)
            default.touch()
            ignored_socket.parent.mkdir(parents=True)
            ignored_socket.touch()
            self.assertEqual(pick().path, str(default), "chat ignores MYTH_OF_ER_HOME and uses the real home")
            self.assertEqual(pick(home=ignored).path, str(ignored_socket), "--home explicitly selects a test tree")
            self.assertEqual(pick(socket="/s/x.sock").path, "/s/x.sock")
            self.assertEqual(pick(MOIRAI_SOCKET="/s/y.sock").path, "/s/y.sock")
            self.assertEqual(pick(socket="/s/x.sock", MOIRAI_SOCKET="/s/y.sock").path, "/s/x.sock", "an option beats a variable")
            with self.assertRaisesRegex(chat.GatewayError, "--home must be an absolute path"):
                pick(home="relative")

    def test_reasoning_uses_gray_ansi_color_and_answers_stay_normal(self):
        out = io.StringIO()
        shown = chat.Chat(NativeClient("/nowhere"), out, color=True)
        shown._write("reasoning", "private plan", None)
        shown._write("text", "public answer", "reasoning")
        self.assertIn("\033[90mprivate plan\033[0m", out.getvalue())
        self.assertTrue(out.getvalue().endswith("\npublic answer"))

    def test_tool_round_limit_is_per_client_and_can_be_overridden(self):
        from unittest import mock
        out = io.StringIO()
        shown = chat.Chat(NativeClient("/nowhere"), out)
        shown.tool_rounds = 2
        calls = [{"id": "call_1", "name": "read_file", "arguments": "{}"}]
        with mock.patch.object(shown, "_round", side_effect=[calls, calls, []]) as turn, \
                mock.patch.object(shown, "_run_call", return_value="contents"):
            shown.send("read it")
        self.assertEqual(turn.call_count, 3)
        self.assertIn("stopped after 2 rounds", out.getvalue())

    def test_run_command_reports_flushed_start_and_end_boundaries(self):
        from unittest import mock

        class RecordingOutput(io.StringIO):
            def __init__(self):
                super().__init__()
                self.snapshots = []

            def flush(self):
                self.snapshots.append(self.getvalue())
                super().flush()

        out = RecordingOutput()
        shown = chat.Chat(mock.Mock(), out)
        shown.workspace = mock.Mock()
        shown.workspace.describe.return_value = ("run: true", "")
        shown.workspace.needs_approval.return_value = False
        shown.workspace.call.side_effect = lambda *_args: (
            self.assertTrue(any("[run_command] start" in text for text in out.snapshots)),
            "exit code 0\n",
        )[1]
        shown.memory_text = mock.Mock(return_value="")
        result = shown._run_call({
            "id": "call_1",
            "name": "run_command",
            "arguments": '{"command":"true"}',
        })
        self.assertEqual(result, "exit code 0\n")
        self.assertTrue(any("[run_command] end" in text for text in out.snapshots))
        text = out.getvalue()
        self.assertLess(text.index("[run_command] start"), text.index("exit code 0"),
                        "the result must be shown after the start boundary")
        self.assertLess(text.index("exit code 0"), text.index("[run_command] end"),
                        "the result must be shown before the end boundary")

    def test_reasoning_command_controls_only_assistant_history(self):
        from unittest import mock
        client, out = mock.Mock(), io.StringIO()
        shown = chat.Chat(client, out, color=True)
        shown.session = "0123456789ABCDEF"
        client.conversation.return_value = {"messages": [
            {"role": "tool", "content": "<think>literal</think>"},
            {"role": "assistant", "content": "<think>plan</think>answer"},
        ]}
        shown.command("/reasoning hide")
        shown.command("/history")
        self.assertNotIn("plan", out.getvalue())
        self.assertIn("tool> <think>literal</think>\nmodel> answer", out.getvalue())
        shown.command("/reasoning show")
        shown.command("/history")
        self.assertIn("model> \033[90mplan\033[0m\nanswer", out.getvalue())

    def test_the_user_approves_a_tool_once_or_always(self):
        from unittest import mock
        shown = chat.Chat(NativeClient("/nowhere"), io.StringIO(), interactive=True)
        for answer, expected in (("y", "yes"), ("n", "no"), ("", "no"), ("s", "suspend"), ("a", "yes")):
            shown.approved.clear()
            with mock.patch("builtins.input", return_value=answer):
                self.assertEqual(shown._decide("run_command", "run: ls", ""), expected, answer)
        with mock.patch("builtins.input", return_value="s"):
            self.assertEqual(shown._decide("edit_file", "edit f", ""), "no")    # only a command can be suspended for
        with mock.patch("builtins.input", side_effect=AssertionError("asked again")):
            self.assertEqual(shown._decide("run_command", "run: ls", ""), "yes")    # "always" was said
            shown.approval = "yes"
            self.assertEqual(shown._decide("edit_file", "edit f", ""), "yes")

    def test_asking_the_user_whether_to_stop_the_model(self):
        from unittest import mock
        client = mock.Mock()
        shown = chat.Chat(client, io.StringIO(), interactive=True)
        shown.session, shown.suspend_policy = "0123456789ABCDEF", "ask"
        with mock.patch("builtins.input", return_value="n"):
            self.assertIn("did not agree", shown._suspend_for({"suspend": True}))
        client.suspend.assert_not_called()
        with mock.patch("builtins.input", return_value="y"):
            self.assertIn("stopped the model", shown._suspend_for({"suspend": True}))
        client.suspend.assert_called_once_with("0123456789ABCDEF")
        self.assertEqual(shown._suspend_for({"suspend": True}), "")    # once for the calls of a round
        client.suspend.side_effect = chat.GatewayError("busy", 409)
        shown.suspended = False
        with mock.patch("builtins.input", return_value="y"):
            self.assertEqual(shown._suspend_for({"suspend": True}), "not suspended: busy")

    def test_the_user_can_have_the_model_stopped_for_any_command(self):
        from unittest import mock
        client = mock.Mock()
        client.memory.return_value = {"free_percent": 60, "level": "normal"}
        shown = chat.Chat(client, io.StringIO(), interactive=True)
        shown.session, shown.suspend_policy = "0123456789ABCDEF", "never"
        shown.workspace = mock.Mock()
        shown.workspace.needs_approval.return_value = True
        shown.workspace.describe.return_value = ("run: make", "")
        shown.workspace.call.return_value = "exit code 0\n"
        with mock.patch("builtins.input", return_value="s"):    # the model did not ask; memory is fine; policy never
            result = shown._run_call({"id": "c", "name": "run_command", "arguments": '{"command": "make", "timeout": 5}'})
        client.suspend.assert_called_once_with("0123456789ABCDEF")
        self.assertIn("stopped the model while this command ran", result)
        client.suspend.reset_mock()
        shown.suspended = False
        with mock.patch("builtins.input", return_value="y"):    # approved without suspending: none is asked for
            result = shown._run_call({"id": "c", "name": "run_command", "arguments": '{"command": "make"}'})
        client.suspend.assert_not_called()
        self.assertNotIn("stopped the model", result)

    def test_events_are_shown_only_when_asked_for(self):
        out = io.StringIO()
        shown = chat.Chat(NativeClient("/nowhere"), out)
        shown._event("tool_call", {"tool": "clock/now", "arguments": "{}"})
        shown._event("tool_result", {"tool": "clock/now", "ok": True, "seconds": 0.02, "result": "12:00"})
        shown._event("wakeup", {"kind": "timer", "note": "tea", "reply": "Your tea is ready."})
        shown._event("suspended", {"conversation": "X", "reason": "memory pressure"})
        shown.show_events = False
        shown._event("tool_call", {"tool": "hidden", "arguments": "{}"})
        text = out.getvalue()
        self.assertIn("[clock/now {}]", text)
        self.assertIn("[clock/now: ok in 0.0 s]", text)
        self.assertIn("timer wake-up (tea): Your tea is ready.", text)
        self.assertIn("stopped the model to free memory", text)
        self.assertNotIn("hidden", text)

    def test_a_compaction_is_told_in_a_line_for_each_step_and_a_summary_not_every_second(self):
        out = io.StringIO()
        shown = chat.Chat(NativeClient("/nowhere"), out)
        runs = {"mode": "runs", "parts": 3, "seconds": 1.0}
        shown._event("compaction_progress", dict(runs, phase="summarizing", part=1, tokens=0))
        shown._event("compaction_progress", dict(runs, phase="summarizing", part=1, tokens=40))   # a repeat: not shown
        shown._event("compaction_progress", dict(runs, phase="summarizing", part=2, tokens=0))
        shown._event("compaction_progress", dict(runs, phase="starting", part=3))
        shown._event("compaction_progress", dict(runs, phase="reading", part=3))
        shown._event("compaction_progress", dict(runs, phase="done", part=3, seconds=36.4))
        lines = out.getvalue().splitlines()
        self.assertEqual([line.strip() for line in lines], [
            "[compacting: summarizing the older messages, part 1 of 3]",
            "[compacting: summarizing the older messages, part 2 of 3]",
            "[compacting: starting a new session]",
            "[compacting: the new session reads the summary]",
            "[compacting: done in 36 s]"])
        self.assertEqual(chat.compaction_line({"phase": "summarizing", "mode": "session", "part": 1, "parts": 1,
                                               "tokens": 180}),
                         "compacting: the model is summarizing the conversation (180 pieces so far)")
        self.assertEqual(chat.compaction_line({"phase": "failed"}), "compacting: failed")


if __name__ == "__main__":
    unittest.main()
