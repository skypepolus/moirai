"""The native C `moirai-chat` MVP against both gateways."""
import http.client
import http.cookiejar
import os
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
import select
import subprocess
import pty
import sys
import tempfile
import threading
import time
import unittest

from tests.test_parity import GatewayFixture, ROOT


def run_chat(fixture, lines, *args, env=None, python=False):
    environment = dict(os.environ)
    if hasattr(fixture, "root"):
        environment["MOIRAI_PATH"] = str(fixture.root / "chat-client")
    environment.update(env or {})
    command = [sys.executable, "-m", "moirai.chat"] if python else [str(ROOT / "build" / "moirai-chat")]
    return subprocess.run(
        [*command, "--socket", fixture.socket, *args],
        input="".join(line + "\n" for line in lines),
        capture_output=True, text=True, cwd=ROOT, timeout=60,
        env=environment)


class CChatTests(unittest.TestCase):
    def each(self, scenario):
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {})
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    def test_streamed_chat_title_history_and_release(self):
        def scenario(fixture):
            done = run_chat(fixture, [
                "hello", "again", "/title My chat", "/history 2", "/quit"],
                "--model", "fake")
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertIn("echo: hello", done.stdout)
            self.assertIn("echo: again", done.stdout)
            self.assertIn("title set", done.stdout)
            [conversation] = fixture.native("conversation.list")["conversations"]
            self.assertEqual((conversation["title"], conversation["messages"], conversation["active"]),
                             ("My chat", 4, False))
        self.each(scenario)

    def test_chat_shows_engine_replay_progress(self):
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {
                    "FAKE_MOIRAE_REPLAY_PROGRESS": "1"})
                try:
                    done = run_chat(
                        fixture, ["hello", "/quit"], "--model", "fake")
                    self.assertEqual((done.returncode, done.stderr), (0, ""))
                    self.assertIn(
                        "replaying 2048/8192 tokens (25.0%)", done.stdout)
                    self.assertIn(
                        "replaying 8192/8192 tokens (100.0%)", done.stdout)
                finally:
                    fixture.close()

    def test_list_last_resume_prefix_and_new(self):
        def scenario(fixture):
            first = run_chat(fixture, ["first question", "/quit"], "--model", "fake")
            self.assertEqual(first.returncode, 0)
            conversation = fixture.native("conversation.list")["conversations"][0]
            resumed = run_chat(fixture, ["second question", "/quit"],
                               "--resume", conversation["id"][:6].lower(), "--model", "fake")
            self.assertEqual((resumed.returncode, resumed.stderr), (0, ""))
            self.assertIn("you> first question", resumed.stdout)
            self.assertIn("echo: second question", resumed.stdout)
            newest = run_chat(fixture, ["/quit"], "--last", "--model", "fake")
            self.assertIn(conversation["id"], newest.stdout)
            listed = run_chat(fixture, [], "--list")
            self.assertEqual(listed.returncode, 0)
            self.assertIn(conversation["id"], listed.stdout)
        self.each(scenario)

    def test_fork_switches_to_an_independent_conversation_and_workspace(self):
        def scenario(fixture):
            with tempfile.TemporaryDirectory() as directory:
                state = Path(directory) / "client"
                workspace = Path(directory) / "workspace"
                workspace.mkdir()
                done = run_chat(
                    fixture, ["hello", "/fork", "continued", "/quit"],
                    "--model", "qwen", "--workspace", str(workspace),
                    env={"MOIRAI_PATH": str(state)})
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                conversations = fixture.native(
                    "conversation.list")["conversations"]
                source = next(item for item in conversations
                              if item["messages"] == 2)
                child = next(item for item in conversations
                             if item["messages"] == 4)
                self.assertNotEqual(source["id"], child["id"])
                self.assertIn(
                    "conversation %s (replay fallback)" % child["id"],
                    done.stdout)
                preference = state / "chat" / "workspaces" / (
                    child["id"] + ".json")
                self.assertTrue(preference.is_file())
                self.assertEqual(
                    json.loads(preference.read_text())["workspace"],
                    str(workspace.resolve()))
                self.assertEqual(
                    [m["role"] for m in fixture.native(
                        "conversation.get", id=source["id"])["messages"]],
                    ["user", "assistant"])
                self.assertEqual(
                    [m["role"] for m in fixture.native(
                        "conversation.get", id=child["id"])["messages"]],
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
            self.assertEqual((first.returncode, first.stderr), (0, ""))
            [source] = fixture.native(
                "conversation.list")["conversations"]
            done = run_chat(
                fixture, ["/resume %s" % source["id"], "/fork",
                          "branch", "/quit"], "--model", "qwen")
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            current = fixture.native(
                "conversation.list")["conversations"]
            child = next(item for item in current
                         if item["messages"] == 4)
            self.assertIn(
                "conversation %s (replay fallback)" % child["id"],
                done.stdout)
            self.assertEqual(
                [m["role"] for m in fixture.native(
                    "conversation.get", id=source["id"])["messages"]],
                ["user", "assistant"])
            self.assertEqual(
                [m["role"] for m in fixture.native(
                    "conversation.get", id=child["id"])["messages"]],
                ["user", "assistant", "user", "assistant"])
        self.each(scenario)

    def test_resume_remembers_workspace_without_relisting_tools(self):
        call = ("<function=run_command>\n<parameter=command>\npwd\n</parameter>\n</function>")
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {
                    "FAKE_MOIRAE_QWEN_CALLS": json.dumps([call])})
                try:
                    with tempfile.TemporaryDirectory() as directory:
                        state = Path(directory) / "client"
                        workspace = Path(directory) / "workspace"
                        workspace.mkdir()
                        environment = {"MOIRAI_PATH": str(state)}
                        first = run_chat(fixture, ["first", "/quit"], "--model", "qwen",
                                         "--workspace", str(workspace), "--yes", env=environment)
                        self.assertEqual((first.returncode, first.stderr), (0, ""))
                        [conversation] = fixture.native("conversation.list")["conversations"]
                        preference = state / "chat" / "workspaces" / (conversation["id"] + ".json")
                        self.assertTrue(preference.is_file())
                        self.assertEqual(preference.stat().st_mode & 0o777, 0o600)
                        self.assertEqual(preference.parent.stat().st_mode & 0o777, 0o700)
                        second = run_chat(fixture, ["/resume %s" % conversation["id"][:6].lower(),
                                                    "/tools", "second", "/quit"], "--model", "qwen", "--yes",
                                          env=environment)
                        self.assertEqual((second.returncode, second.stderr), (0, ""))
                        canonical = workspace.resolve()
                        self.assertIn("restored workspace %s" % canonical, second.stdout)
                        self.assertIn("workspace %s" % canonical, second.stdout)
                        self.assertIn("exit code 0\n%s" % canonical, second.stdout)
                        [engine] = [path for path in (fixture.root / "sessions").iterdir()
                                    if (path / "input_frames").exists()]
                        self.assertEqual((engine / "input_frames").read_bytes().count(b"# Tools"), 1)
                finally:
                    fixture.close()

    def test_edit_file_advertises_split_rounds_in_the_native_client(self):
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation)
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        done = run_chat(
                            fixture, ["hello", "/quit"], "--model", "qwen",
                            "--workspace", workspace, "--yes")
                        self.assertEqual((done.returncode, done.stderr), (0, ""))
                        frames = b"".join(
                            path.read_bytes() for path in
                            (fixture.root / "sessions").glob("*/input_frames"))
                        edit = frames.index(b'edit_file')
                        advertised = frames[max(0, edit - 600):edit + 1000]
                        self.assertIn(b"LIMIT: tool-call bodies in one reply total at most 16 KiB", advertised)
                        self.assertIn(b"continue in later tool rounds", advertised)
                        self.assertIn(b"never retry an unchanged oversized payload", advertised)
                finally:
                    fixture.close()

    def test_workspace_tools_are_omitted_for_unsupported_models(self):
        template = "qwen2.5-32b"
        model = "t-" + template
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, templates=(template,))
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        done = run_chat(
                            fixture, ["/tools", "hello", "/quit"], "--model", model,
                            "--workspace", workspace)
                        self.assertEqual((done.returncode, done.stderr), (0, ""))
                        self.assertIn("does not support client-owned tools", done.stdout)
                        self.assertIn("workspace tools are unavailable", done.stdout)
                        self.assertIn("hello", done.stdout)
                        frames = b"".join(
                            path.read_bytes() for path in
                            (fixture.root / "sessions").glob("*/input_frames"))
                        self.assertNotIn(b"# Tools", frames)
                finally:
                    fixture.close()

    def test_muse_workspace_tool_round_trip(self):
        template = "muse-glimmer-1.5-30b"
        call = (
            '<atem:function_calls>\n<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">note.txt</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>')
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(
                    implementation, {"FAKE_MOIRAE_MUSE_CALLS": json.dumps([call])},
                    templates=(template,))
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        Path(workspace, "note.txt").write_text("Muse tool output\n")
                        done = run_chat(
                            fixture, ["read it", "/quit"], "--model", "t-" + template,
                            "--workspace", workspace)
                        self.assertEqual((done.returncode, done.stderr), (0, ""))
                        self.assertIn("Muse remembered answer", done.stdout)
                        self.assertIn("Muse tool output", done.stdout)
                        frames = b"".join(
                            path.read_bytes() for path in
                            (fixture.root / "sessions").glob("*/input_frames"))
                        self.assertIn(b"<atem:function_calls>", frames)
                        self.assertIn(b"<tool_output name=\"read_file\">", frames)
                finally:
                    fixture.close()

    def test_resume_reports_a_missing_workspace_and_no_workspace_can_clear_it(self):
        def scenario(fixture):
            with tempfile.TemporaryDirectory() as directory:
                state = Path(directory) / "client"
                workspace = Path(directory) / "workspace"
                workspace.mkdir()
                environment = {"MOIRAI_PATH": str(state)}
                first = run_chat(fixture, ["first", "/quit"], "--model", "qwen",
                                 "--workspace", str(workspace), env=environment)
                self.assertEqual((first.returncode, first.stderr), (0, ""))
                [conversation] = fixture.native("conversation.list")["conversations"]
                preference = state / "chat" / "workspaces" / (conversation["id"] + ".json")
                workspace.rmdir()
                resumed = run_chat(fixture, ["/tools", "/quit"], "--model", "qwen",
                                   "--resume", conversation["id"], env=environment)
                self.assertEqual(resumed.returncode, 0, resumed.stderr)
                self.assertIn("saved workspace %s could not be restored" % workspace.resolve(),
                              resumed.stderr)
                self.assertIn("no tools", resumed.stdout)
                disabled = run_chat(fixture, ["/tools", "/quit"], "--model", "qwen",
                                    "--resume", conversation["id"], "--no-workspace", env=environment)
                self.assertEqual(disabled.returncode, 0, disabled.stderr)
                self.assertIn("no tools", disabled.stdout)
                self.assertFalse(preference.exists())
        self.each(scenario)

    def test_resume_remembers_read_only_tools(self):
        def scenario(fixture):
            with tempfile.TemporaryDirectory() as directory:
                state = Path(directory) / "client"
                workspace = Path(directory) / "workspace"
                workspace.mkdir()
                environment = {"MOIRAI_PATH": str(state)}
                first = run_chat(fixture, ["first", "/quit"], "--model", "qwen",
                                 "--workspace", str(workspace), "--read-only", env=environment)
                self.assertEqual((first.returncode, first.stderr), (0, ""))
                [conversation] = fixture.native("conversation.list")["conversations"]
                second = run_chat(fixture, ["/resume %s" % conversation["id"], "/tools", "/quit"],
                                  "--model", "qwen", env=environment)
                self.assertEqual((second.returncode, second.stderr), (0, ""))
                self.assertIn(" (read-only)", second.stdout)
                self.assertNotIn(", edit_file,", second.stdout)
        self.each(scenario)

    def test_keep_does_not_block_new_or_model_switch(self):
        def scenario(fixture):
            done = run_chat(fixture, [
                "first", "/new", "second", "/model fake", "third", "/quit"],
                "--model", "fake", "--keep")
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            conversations = fixture.native("conversation.list")["conversations"]
            self.assertEqual(len(conversations), 2)
            self.assertTrue(any(item["active"] for item in conversations))
        self.each(scenario)

    def test_model_switch_keeps_the_conversation_for_replay(self):
        def scenario(fixture):
            done = run_chat(fixture, ["first", "/model fake", "second", "/quit"],
                            "--model", "fake")
            self.assertEqual(done.returncode, 0)
            conversations = fixture.native("conversation.list")["conversations"]
            self.assertEqual(len(conversations), 1)
            self.assertEqual(conversations[0]["messages"], 4)
        self.each(scenario)

    def test_piped_input_has_no_prompt_noise_and_moirai_socket_wins(self):
        def scenario(fixture):
            environment = dict(os.environ, MOIRAI_SOCKET=fixture.socket)
            done = subprocess.run(
                [str(ROOT / "build" / "moirai-chat"), "--model", "fake", "--list"],
                capture_output=True, text=True, env=environment, timeout=30)
            self.assertEqual(done.returncode, 0)
            self.assertNotIn("you>", done.stdout)
        self.each(scenario)

    def test_home_explicitly_selects_the_socket_instead_of_myth_home(self):
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {})
                try:
                    with tempfile.TemporaryDirectory(prefix="moirai-chat-home-") as home:
                        target = Path(home) / ".moirai" / "run" / "moirai.sock"
                        target.parent.mkdir(parents=True)
                        target.symlink_to(fixture.socket)
                        ignored = tempfile.TemporaryDirectory(prefix="moirai-chat-ignored-")
                        self.addCleanup(ignored.cleanup)
                        ignored_target = Path(ignored.name) / ".moirai" / "run" / "moirai.sock"
                        ignored_target.parent.mkdir(parents=True)
                        ignored_target.symlink_to(fixture.socket)
                        environment = dict(os.environ, MYTH_OF_ER_HOME=ignored.name)
                        environment.pop("MOIRAI_PATH", None)
                        environment.pop("MOIRAI_SOCKET", None)
                        done = subprocess.run(
                            [str(ROOT / "build" / "moirai-chat"), "--home", home,
                             "--model", "fake", "--list"],
                            capture_output=True, text=True, cwd=ROOT, env=environment, timeout=30)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        home_only = tempfile.TemporaryDirectory(prefix="moirai-chat-real-home-")
                        self.addCleanup(home_only.cleanup)
                        without_home = subprocess.run(
                            [str(ROOT / "build" / "moirai-chat"), "--model", "fake", "--list"],
                            capture_output=True, text=True, cwd=ROOT,
                            env=dict(environment, HOME=home_only.name), timeout=30)
                        self.assertEqual(without_home.returncode, 1)
                        self.assertIn(str(Path(home_only.name) / ".moirai" / "run" / "moirai.sock"),
                                      without_home.stderr)
                finally:
                    fixture.close()

    def test_tool_round_option_is_positive(self):
        bad = subprocess.run(
            [str(ROOT / "build" / "moirai-chat"), "--tool-rounds", "0", "--list"],
            capture_output=True, text=True, cwd=ROOT, timeout=30)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("positive integer", bad.stderr)

    def test_tool_round_default_is_256_in_both_clients(self):
        from moirai.chat import Chat, MAX_ROUNDS
        self.assertEqual(MAX_ROUNDS, 256)
        self.assertEqual(Chat(object()).tool_rounds, 256)
        python = subprocess.run(
            [__import__("sys").executable, "-m", "moirai.chat", "--help"],
            capture_output=True, text=True, cwd=ROOT, timeout=30)
        c = subprocess.run(
            [str(ROOT / "build" / "moirai-chat"), "--help"],
            capture_output=True, text=True, cwd=ROOT, timeout=30)
        self.assertIn("default: 256", " ".join(python.stdout.split()))
        self.assertEqual(c.returncode, 0, c.stderr)
        self.assertIn("default: 256", " ".join(c.stderr.split()))

    def test_tool_round_limit_stops_at_the_overridden_value(self):
        call = ("<function=read_file>\n<parameter=path>\nnote.txt\n"
                "</parameter>\n</function>")
        fixture = GatewayFixture("c", {
            "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps([call]),
            "FAKE_MOIRAE_QWEN_ALWAYS": "1",
        })
        try:
            with tempfile.TemporaryDirectory() as workspace:
                Path(workspace, "note.txt").write_text("the note\n")
                clients = {
                    "python": [__import__("sys").executable, "-m", "moirai.chat"],
                    "c": [str(ROOT / "build" / "moirai-chat")],
                }
                for name, command in clients.items():
                    with self.subTest(client=name):
                        done = subprocess.run(
                            command + ["--socket", fixture.socket, "--model", "qwen",
                                       "--workspace", workspace, "--tool-rounds", "1"],
                            input="read it\n/quit\n", capture_output=True, text=True,
                            cwd=ROOT, timeout=60)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertIn("stopped after 1 rounds", done.stdout)
        finally:
            fixture.close()

    def test_both_clients_show_and_hide_reasoning_live_and_on_resume(self):
        for implementation in ("python", "c"):
            for template, channel, thought in (("muse-glimmer-1.5-30b-kivi8-g128", "MUSE", "Planning."),
                                               ("deepseek-r1", "QWEN", "Plan it."),
                                               ("granite-4.2-30b", "QWEN", "Plan it.")):
                fixture = GatewayFixture(implementation, {"FAKE_MOIRAE_%s_CALLS" % channel: "[]"},
                                         chat_template=template)
                try:
                    for python in (False, True):
                        with self.subTest(gateway=implementation, model=template, python=python):
                            shown = run_chat(fixture, ["question", "/history", "/quit"],
                                             "--model", "fake", python=python)
                            hidden = run_chat(fixture, ["next", "/quit"], "--last", "--hide-reasoning",
                                              python=python)
                            for result in (shown, hidden):
                                self.assertEqual((result.returncode, result.stderr), (0, ""))
                                self.assertEqual(result.stdout.count("Checking."), 2, result.stdout)
                                self.assertNotRegex(result.stdout, r"</?think>|\033\[")
                            self.assertEqual(shown.stdout.count(thought), 2)
                            self.assertNotIn(thought, hidden.stdout)
                finally:
                    fixture.close()

    def test_history_preserves_examples_and_hides_only_assistant_reasoning(self):
        from tests.test_native import USER, exchange, turn
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_SHORT_REPLY": "1"})
        self.addCleanup(fixture.close)
        example = "Use <think>example</think> or `</think>`."
        history = [
            USER("<think>literal</think>"), {"role": "assistant", "content": example},
            USER("next"), {"role": "assistant", "content": "<think>first</think>One.<think>second</think>Two. `<think>`"},
            USER("last"), {"role": "assistant", "content": "<think>unfinished"},
        ]
        frames = exchange(fixture, turn(model="qwen", conversation="new", history=history,
                                        input=USER("answer"), thinking=False))
        session = frames[0]["conversation"]
        fixture.release(session)
        stored = fixture.native("conversation.get", id=session)["messages"]
        for python in (False, True):
            with self.subTest(python=python):
                shown = run_chat(fixture, ["/quit"], "--resume", session, python=python)
                hidden = run_chat(fixture, ["/resume " + session, "/quit"], "--hide-reasoning", python=python)
                for result in (shown, hidden):
                    self.assertEqual((result.returncode, result.stderr), (0, ""))
                    self.assertIn("you> <think>literal</think>", result.stdout)
                    self.assertIn("model> " + example, result.stdout)
                    self.assertIn("model> ok", result.stdout)
                self.assertIn("first\nOne.\nsecond\nTwo. `<think>`", shown.stdout)
                self.assertIn("model> unfinished", shown.stdout)
                self.assertIn("model> One.Two. `<think>`", hidden.stdout)
                self.assertNotRegex(hidden.stdout, "first|second|unfinished")
        self.assertEqual(fixture.native("conversation.get", id=session)["messages"], stored)

    def test_no_think_keeps_the_answer_after_client_tool_results(self):
        from tests.test_native import CALL
        fixture = GatewayFixture("python", {"FAKE_MOIRAE_QWEN_CALLS": json.dumps([CALL]),
                                            "FAKE_MOIRAE_SHORT_REPLY": "1"})
        self.addCleanup(fixture.close)
        with tempfile.TemporaryDirectory() as workspace:
            Path(workspace, "README.md").write_text("Note.")
            result = run_chat(fixture, ["read it", "/quit"], "--model", "qwen", "--workspace", workspace,
                              "--no-think", "--hide-reasoning")
            self.assertEqual((result.returncode, result.stderr), (0, ""))
            self.assertIn("model> ok", result.stdout)
            self.assertNotIn("</think>", result.stdout)

    def test_reasoning_is_gray_only_when_stdout_is_a_terminal(self):
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_QWEN_CALLS": "[]"})
        master = slave = None
        try:
            master, slave = pty.openpty()
            output = bytearray()

            def read_terminal():
                while True:
                    try:
                        chunk = os.read(master, 65536)
                    except OSError:
                        return
                    if not chunk:
                        return
                    output.extend(chunk)

            reader = threading.Thread(target=read_terminal, daemon=True)
            reader.start()
            env = dict(os.environ, MOIRAI_PATH=str(fixture.root / "chat-client"))
            env.pop("NO_COLOR", None)
            process = subprocess.Popen(
                [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                 "--model", "qwen"],
                stdin=slave, stdout=slave, stderr=subprocess.PIPE,
                cwd=ROOT, env=env)
            os.write(master, b"think about it\n/history\n/quit\n")
            _, error = process.communicate(timeout=60)
            os.close(slave)
            slave = None
            reader.join(timeout=5)
            self.assertEqual(output.count(b"\033[90mPlan it.\r\n\033[0m\r\nChecking."), 2, output)
            self.assertNotIn(b"</think>", output)
            self.assertEqual(process.returncode, 0, error)
            plain = subprocess.run(
                [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                 "--model", "qwen"],
                input=b"plain stream\n/quit\n", capture_output=True, cwd=ROOT, timeout=60)
            self.assertNotIn(b"\033[90m", plain.stdout)
        finally:
            if master is not None:
                os.close(master)
            if slave is not None:
                os.close(slave)
            fixture.close()

    def test_run_command_start_and_end_are_visible_while_the_command_runs(self):
        call = ("<function=run_command>\n<parameter=command>"
                "printf %s STREAM_''FIRST; sleep 2; printf %s STREAM_''LAST\n"
                "</parameter>\n</function>")
        fixture = GatewayFixture("c", {
            "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps([call]),
        })
        try:
            with tempfile.TemporaryDirectory() as workspace:
                clients = {
                    "python": [__import__("sys").executable, "-m", "moirai.chat"],
                    "c": [str(ROOT / "build" / "moirai-chat")],
                }
                for name, command in clients.items():
                    with self.subTest(client=name):
                        process = subprocess.Popen(
                            command + ["--socket", fixture.socket, "--model", "qwen",
                                       "--workspace", workspace, "--yes"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=ROOT)
                        self.assertIsNotNone(process.stdin)
                        self.assertIsNotNone(process.stdout)
                        process.stdin.write(b"run it\n/quit\n")
                        process.stdin.flush()
                        seen = bytearray()
                        deadline = time.monotonic() + 10
                        while b"STREAM_FIRST" not in seen and time.monotonic() < deadline:
                            ready, _, _ = __import__("select").select(
                                [process.stdout], [], [], 0.1)
                            if ready:
                                seen.extend(os.read(process.stdout.fileno(), 65536))
                        self.assertIn(b"[run_command] start", seen)
                        self.assertIn(b"STREAM_FIRST", seen,
                                      "command output was buffered until the command exited")
                        self.assertNotIn(b"STREAM_LAST", seen)
                        self.assertIsNone(process.poll(), "command output was not visible while it was running")
                        rest, error = process.communicate(timeout=30)
                        output = bytes(seen) + rest
                        self.assertEqual(process.returncode, 0, error)
                        self.assertLess(output.index(b"[run_command] start"),
                                        output.index(b"exit code 0"),
                                        "the result must be shown after the start boundary")
                        self.assertLess(output.index(b"exit code 0"),
                                        output.index(b"[run_command] end"),
                                        "the result must be shown before the end boundary")
        finally:
            fixture.close()

    def test_reasoning_is_visible_before_the_model_finishes_with_client_tools(self):
        for implementation in ("python", "c"):
            with self.subTest(gateway=implementation):
                fixture = GatewayFixture(
                    implementation, {"FAKE_MOIRAE_REASONING_STAGE": "1"})
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        clients = {
                            "python": [sys.executable, "-m", "moirai.chat"],
                            "c": [str(ROOT / "build" / "moirai-chat")],
                        }
                        for name, command in clients.items():
                            with self.subTest(gateway=implementation, client=name):
                                for marker in (fixture.root / "sessions").glob("*/reasoning_*"):
                                    marker.unlink()
                                process = subprocess.Popen(
                                    command + ["--socket", fixture.socket, "--model", "qwen",
                                               "--workspace", workspace],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, cwd=ROOT)
                                try:
                                    process.stdin.write(b"think first\n/quit\n")
                                    process.stdin.flush()
                                    waiting = []
                                    deadline = time.monotonic() + 10
                                    while not waiting and time.monotonic() < deadline:
                                        waiting = list(
                                            (fixture.root / "sessions").glob("*/reasoning_waiting"))
                                        if not waiting:
                                            time.sleep(0.02)
                                    self.assertTrue(waiting, "the model did not pause in reasoning")
                                    seen = bytearray()
                                    deadline = time.monotonic() + 3
                                    while b"Plannin" not in seen and time.monotonic() < deadline:
                                        ready, _, _ = select.select(
                                            [process.stdout], [], [], 0.1)
                                        if ready:
                                            seen.extend(os.read(process.stdout.fileno(), 65536))
                                    self.assertIn(
                                        b"Plannin", seen,
                                        "reasoning was buffered until the model finished")
                                    self.assertIsNone(process.poll())
                                finally:
                                    for marker in (fixture.root / "sessions").glob("*/reasoning_waiting"):
                                        marker.with_name("reasoning_release").touch()
                                rest, error = process.communicate(timeout=30)
                                self.assertEqual(process.returncode, 0, error)
                                self.assertIn(b"The live answer.", bytes(seen) + rest)
                finally:
                    fixture.close()

    def test_normal_answer_is_visible_before_the_model_finishes_with_client_tools(self):
        import pty

        for implementation in ("python", "c"):
            with self.subTest(gateway=implementation):
                fixture = GatewayFixture(
                    implementation, {"FAKE_MOIRAE_TEXT_STAGE": "1"})
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        clients = {
                            "python": [sys.executable, "-m", "moirai.chat"],
                            "c": [str(ROOT / "build" / "moirai-chat")],
                        }
                        for name, command in clients.items():
                            with self.subTest(gateway=implementation, client=name):
                                for marker in (fixture.root / "sessions").glob("*/text_*"):
                                    marker.unlink()
                                master, slave = pty.openpty()
                                process = None
                                seen = bytearray()
                                try:
                                    process = subprocess.Popen(
                                        command + ["--socket", fixture.socket, "--model", "qwen",
                                                   "--workspace", workspace],
                                        stdin=slave, stdout=slave, stderr=subprocess.PIPE, cwd=ROOT)
                                    os.write(master, b"answer plainly\n/quit\n")
                                    waiting = []
                                    deadline = time.monotonic() + 10
                                    while not waiting and time.monotonic() < deadline:
                                        waiting = list(
                                            (fixture.root / "sessions").glob("*/text_waiting"))
                                        if not waiting:
                                            time.sleep(0.02)
                                    self.assertTrue(waiting, "the model did not pause in its answer")
                                    deadline = time.monotonic() + 3
                                    while b"STREAMED_NORMAL_FIRST" not in seen and time.monotonic() < deadline:
                                        ready, _, _ = select.select(
                                            [master], [], [], 0.1)
                                        if ready:
                                            seen.extend(os.read(master, 65536))
                                    self.assertIn(
                                        b"STREAMED_NORMAL_FIRST", seen,
                                        "the ordinary answer was buffered until the model finished")
                                    self.assertNotIn(b"STREAMED_NORMAL_LAST", seen)
                                    self.assertIsNone(process.poll())
                                finally:
                                    for marker in (fixture.root / "sessions").glob("*/text_waiting"):
                                        marker.with_name("text_release").touch()
                                    deadline = time.monotonic() + 30
                                    while process and process.poll() is None and time.monotonic() < deadline:
                                        ready, _, _ = select.select([master], [], [], 0.1)
                                        if ready:
                                            try:
                                                seen.extend(os.read(master, 65536))
                                            except OSError:
                                                break
                                    if process:
                                        process.wait(timeout=5)
                                        error = process.stderr.read()
                                        process.stderr.close()
                                        output = bytes(seen)
                                        self.assertEqual(process.returncode, 0, error)
                                        self.assertIn(b"STREAMED_NORMAL_LAST", output)
                                        self.assertNotIn(b"<tool_call>", output)
                                    os.close(master)
                                    os.close(slave)
                finally:
                    fixture.close()

    def test_reasoning_of_a_format_repair_stays_live_in_both_chat_clients(self):
        bad = "<function=run_command>\n<parameter=command>\necho nope\n</function>"
        good = ("<function=run_command>\n<parameter=command>\n"
                "echo fixed\n</parameter>\n</function>")
        for implementation in ("python", "c"):
            for client_name, command in (
                    ("python", [sys.executable, "-m", "moirai.chat"]),
                    ("c", [str(ROOT / "build" / "moirai-chat")])):
                with self.subTest(gateway=implementation, client=client_name):
                    fixture = GatewayFixture(implementation, {
                        "FAKE_MOIRAE_QWEN_CALLS": json.dumps([bad]),
                        "FAKE_MOIRAE_QWEN_REPAIR_CALLS": json.dumps([good]),
                        "FAKE_MOIRAE_REPAIR_REASONING_STAGE": "1",
                        "FAKE_MOIRAE_ROLLBACK": "1",
                        "FAKE_MOIRAE_TRACK_USAGE": "1",
                    })
                    try:
                        with tempfile.TemporaryDirectory() as workspace:
                            process = subprocess.Popen(
                                command + ["--socket", fixture.socket, "--model", "qwen",
                                           "--workspace", workspace, "--yes"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, cwd=ROOT)
                            try:
                                process.stdin.write(b"run it\n/quit\n")
                                process.stdin.flush()
                                waiting = []
                                deadline = time.monotonic() + 10
                                while not waiting and time.monotonic() < deadline:
                                    waiting = list(
                                        (fixture.root / "sessions").glob("*/repair_reasoning_waiting"))
                                    if not waiting:
                                        time.sleep(0.02)
                                self.assertTrue(waiting, "the repair did not pause in reasoning")
                                seen = bytearray()
                                deadline = time.monotonic() + 3
                                while seen.count(b"Plan it.") < 2 and time.monotonic() < deadline:
                                    ready, _, _ = select.select([process.stdout], [], [], 0.1)
                                    if ready:
                                        seen.extend(os.read(process.stdout.fileno(), 65536))
                                self.assertGreaterEqual(
                                    seen.count(b"Plan it."), 2,
                                    "the correction's reasoning was not streamed")
                                self.assertIsNone(process.poll())
                            finally:
                                for marker in (fixture.root / "sessions").glob("*/repair_reasoning_waiting"):
                                    marker.with_name("repair_reasoning_release").touch()
                            rest, error = process.communicate(timeout=30)
                            self.assertEqual(process.returncode, 0, error)
                            self.assertIn(b"[run_command] start", bytes(seen) + rest)
                    finally:
                        fixture.close()

    def test_a_rejected_provisional_answer_is_erased_lazily_in_ansi_terminals(self):
        import pty

        bad = "<function=run_command>\n<parameter=command>\necho nope\n</function>"
        good = ("<function=run_command>\n<parameter=command>\n"
                    "echo fixed\n</parameter>\n</function>")
        for implementation in ("python", "c"):
            for client_name, command in (
                        ("python", [sys.executable, "-m", "moirai.chat"]),
                        ("c", [str(ROOT / "build" / "moirai-chat")])):
                    with self.subTest(gateway=implementation, client=client_name):
                        fixture = GatewayFixture(implementation, {
                            "FAKE_MOIRAE_QWEN_CALLS": json.dumps([bad]),
                            "FAKE_MOIRAE_QWEN_REPAIR_CALLS": json.dumps([good]),
                            "FAKE_MOIRAE_ROLLBACK": "1",
                        })
                        master = slave = None
                        try:
                            with tempfile.TemporaryDirectory() as workspace:
                                master, slave = pty.openpty()
                                process = subprocess.Popen(
                                    command + ["--socket", fixture.socket, "--model", "qwen",
                                               "--workspace", workspace, "--yes"],
                                    stdin=slave, stdout=slave, stderr=subprocess.PIPE, cwd=ROOT)
                                os.write(master, b"run it\n/quit\n")
                                output = bytearray()
                                deadline = time.monotonic() + 30
                                while process.poll() is None and time.monotonic() < deadline:
                                    ready, _, _ = select.select([master], [], [], 0.1)
                                    if ready:
                                        try:
                                            output.extend(os.read(master, 65536))
                                        except OSError:
                                            break
                                process.wait(timeout=5)
                                while select.select([master], [], [], 0)[0]:
                                    try:
                                        output.extend(os.read(master, 65536))
                                    except OSError:
                                        break
                                error = process.stderr.read()
                                process.stderr.close()
                                self.assertEqual(process.returncode, 0, error)
                                self.assertIn(b"\0337", output)
                                self.assertIn(b"\0338\033[J", output)
                                self.assertIn(b"echo fixed", output)
                                first_erase = output.index(b"\0338\033[J")
                                self.assertNotIn(b"<function=run_command>", output[:first_erase])
                        finally:
                            if master is not None:
                                os.close(master)
                            if slave is not None:
                                os.close(slave)
                            fixture.close()

    def test_read_file_client_tool_round_trip(self):
        def scenario(fixture):
            with tempfile.TemporaryDirectory() as workspace:
                Path(workspace, "note.txt").write_text("the secret is 42\n")
                fixture = fixture
                done = run_chat(fixture, ["what is in note.txt?", "/quit"],
                                "--model", "qwen", "--workspace", workspace)
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                self.assertIn("[read_file", done.stdout)
                self.assertIn("the secret is 42", done.stdout)
                self.assertNotIn("<function=read_file>", done.stdout)
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {
                    "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps([
                        "<function=read_file>\n<parameter=path>\nnote.txt\n</parameter>\n</function>"
                    ])
                })
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    def test_search_client_tool_round_trip(self):
        call = ("<function=search>\n<parameter=pattern>\n</parameter>\n"
                "<parameter=glob>\n*.md\n</parameter>\n</function>")
        fixture = GatewayFixture("c", {
            "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps([call])
        })
        try:
            with tempfile.TemporaryDirectory() as workspace:
                Path(workspace, "one.md").write_text("docs\n")
                Path(workspace, "two.py").write_text("not selected\n")
                for directory in (".venv-vector", ".venv-1"):
                    Path(workspace, directory).mkdir()
                    Path(workspace, directory, "generated.md").write_text("generated\n")
                done = run_chat(fixture, ["find it", "/quit"], "--model", "qwen",
                                "--workspace", workspace)
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                self.assertIn("one.md", done.stdout)
                self.assertNotIn("two.py", done.stdout)
                self.assertNotIn("generated.md", done.stdout)
        finally:
            fixture.close()

    def test_approved_edit_and_command_round_trip(self):
        calls = [
            "<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n"
            "<parameter=old_text>\nold\n</parameter>\n<parameter=new_text>\nnew\n</parameter>\n</function>",
            "<function=run_command>\n<parameter=command>\ncat f.txt\n</parameter>\n</function>"
        ]
        def scenario(fixture, workspace):
            (workspace / "f.txt").write_text("old\n")
            done = run_chat(fixture, ["change it", "/quit"], "--model", "qwen",
                            "--workspace", str(workspace), "--yes")
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertEqual((workspace / "f.txt").read_text(), "new\n")
            self.assertIn("exit code 0", done.stdout)
            self.assertIn("new", done.stdout)
        for implementation in ("python", "c"):
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, {
                    "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps(calls)
                })
                try:
                    with tempfile.TemporaryDirectory() as workspace:
                        scenario(fixture, Path(workspace))
                finally:
                    fixture.close()

    def test_run_command_timeout_limit_is_thirty_minutes_in_both_clients(self):
        for timeout, expected in ((1800, "exit code 0"), (1801, "1 to 1800")):
            call = ("<function=run_command>\n<parameter=command>"
                    "true\n</parameter>\n<parameter=timeout>\n%s\n"
                    "</parameter>\n</function>" % timeout)
            fixture = GatewayFixture("c", {
                "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps([call])
            })
            try:
                with tempfile.TemporaryDirectory() as workspace:
                    clients = {
                        "python": [__import__("sys").executable, "-m", "moirai.chat"],
                        "c": [str(ROOT / "build" / "moirai-chat")],
                    }
                    for name, command in clients.items():
                        with self.subTest(client=name, timeout=timeout):
                            done = subprocess.run(
                                command + ["--socket", fixture.socket, "--model", "qwen",
                                           "--workspace", workspace, "--yes"],
                                input="run it\n/quit\n", capture_output=True,
                                text=True, cwd=ROOT, timeout=60)
                            self.assertEqual(done.returncode, 0, done.stderr)
                            self.assertIn(expected, done.stdout)
            finally:
                fixture.close()

    def test_edit_refuses_a_final_symlink_outside_workspace(self):
        call = ("<function=edit_file>\n<parameter=path>\nlinked.txt\n</parameter>\n"
                "<parameter=old_text>\noutside\n</parameter>\n"
                "<parameter=new_text>\nchanged\n</parameter>\n</function>")
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_QWEN_CALLS":
                                      __import__("json").dumps([call])})
        try:
            with tempfile.TemporaryDirectory() as workspace, \
                    tempfile.NamedTemporaryFile("w", delete=False) as outside:
                outside.write("outside\n")
                outside.close()
                Path(workspace, "linked.txt").symlink_to(outside.name)
                done = run_chat(fixture, ["change it", "/quit"], "--model", "qwen",
                                "--workspace", workspace, "--yes")
                self.assertEqual(done.returncode, 0)
                self.assertEqual(Path(outside.name).read_text(), "outside\n")
                self.assertIn("does not exist", done.stdout)
                os.unlink(outside.name)
        finally:
            fixture.close()

    def test_edit_refuses_a_symlinked_parent_outside_workspace(self):
        call = ("<function=edit_file>\n<parameter=path>\nlinked/f.txt\n</parameter>\n"
                "<parameter=old_text>\noutside\n</parameter>\n"
                "<parameter=new_text>\nchanged\n</parameter>\n</function>")
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_QWEN_CALLS":
                                      __import__("json").dumps([call])})
        try:
            with tempfile.TemporaryDirectory() as workspace, \
                    tempfile.TemporaryDirectory() as outside:
                Path(outside, "f.txt").write_text("outside\n")
                Path(workspace, "linked").symlink_to(outside, target_is_directory=True)
                done = run_chat(fixture, ["change it", "/quit"], "--model", "qwen",
                                "--workspace", workspace, "--yes")
                self.assertEqual(done.returncode, 0)
                self.assertEqual(Path(outside, "f.txt").read_text(), "outside\n")
                self.assertIn("inside the workspace", done.stdout)
        finally:
            fixture.close()

    def test_gateway_approval_edit_and_suspend(self):
        edit = ("<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n"
                "<parameter=old_text>\nold\n</parameter>\n<parameter=new_text>\nnew\n</parameter>\n</function>")
        command = "<function=run_command>\n<parameter=command>\necho built\n</parameter>\n</function>"
        def answer(fixture, decision, seen):
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                pending = fixture.native("approval.list")["approvals"]
                if pending:
                    seen.append(pending[0])
                    fixture.native("approval.decide", id=pending[0]["id"],
                                   decision=decision, by="dashboard")
                    return
                time.sleep(.05)
        for call, decision, changed in ((edit, "approve", True), (command, "suspend", False)):
            fixture = GatewayFixture("c", {
                "FAKE_MOIRAE_QWEN_CALLS": __import__("json").dumps([call])
            })
            try:
                with tempfile.TemporaryDirectory() as workspace:
                    Path(workspace, "f.txt").write_text("old\n")
                    seen = []
                    thread = threading.Thread(target=answer, args=(fixture, decision, seen))
                    thread.start()
                    done = run_chat(fixture, ["do it", "/quit"], "--model", "qwen",
                                    "--workspace", workspace, "--approvals", "gateway")
                    thread.join(10)
                    self.assertEqual((done.returncode, done.stderr), (0, ""))
                    self.assertTrue(seen)
                    self.assertIn("waiting for an answer", done.stdout)
                    if changed: self.assertEqual(Path(workspace, "f.txt").read_text(), "new\n")
                    else: self.assertIn("built", done.stdout)
            finally:
                fixture.close()

    def test_both_approval_accepts_the_dashboard_first_and_shows_a_safe_diff(self):
        edit = ("<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n"
                "<parameter=old_text>\nold\n</parameter>\n"
                "<parameter=new_text>\nnew\\u001b[2J\n</parameter>\n</function>")
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_QWEN_CALLS":
                                      __import__("json").dumps([edit])})
        master = slave = None
        try:
            with tempfile.TemporaryDirectory() as workspace:
                Path(workspace, "f.txt").write_text("old\n")
                master, slave = pty.openpty()
                process = subprocess.Popen(
                    [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                     "--model", "qwen", "--workspace", workspace, "--approvals", "both"],
                    stdin=slave, stdout=subprocess.PIPE, text=True, cwd=ROOT)
                os.write(master, b"change it\n")
                seen = []
                thread = threading.Thread(target=lambda: self._answer_after_pending(fixture, seen))
                thread.start()
                thread.join(10)
                os.write(master, b"/quit\n")
                output = process.communicate(timeout=20)[0]
                self.assertEqual(process.returncode, 0)
                self.assertIn("-old", output)
                self.assertIn("+new", output)
                self.assertNotIn("\x1b[2J", output)
                self.assertTrue(seen)
        finally:
            fixture.close()
            if master is not None: os.close(master)
            if slave is not None: os.close(slave)

    def test_both_approval_terminal_answer_wins_then_dashboard_is_late(self):
        edit = ("<function=edit_file>\n<parameter=path>\nf.txt\n</parameter>\n"
            "<parameter=old_text>\nold\n</parameter>\n"
            "<parameter=new_text>\nnew\n</parameter>\n</function>")
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_QWEN_CALLS":
                                  __import__("json").dumps([edit])})
        master = slave = None
        try:
            with tempfile.TemporaryDirectory() as workspace:
                Path(workspace, "f.txt").write_text("old\n")
                master, slave = pty.openpty()
                process = subprocess.Popen(
                    [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
                     "--model", "qwen", "--workspace", workspace, "--approvals", "both"],
                    stdin=slave, stdout=subprocess.PIPE, text=True, cwd=ROOT)
                os.write(master, b"change it\n")
                deadline = time.monotonic() + 20
                seen = None
                while time.monotonic() < deadline:
                    pending = fixture.native("approval.list")["approvals"]
                    if pending:
                        seen = pending[0]
                        break
                    time.sleep(.05)
                self.assertIsNotNone(seen)
                os.write(master, b"y\n/quit\n")
                output = process.communicate(timeout=20)[0]
                self.assertEqual(process.returncode, 0)
                self.assertEqual(Path(workspace, "f.txt").read_text(), "new\n")
                self.assertIn("edited f.txt", output)
        finally:
            fixture.close()
            if master is not None: os.close(master)
            if slave is not None: os.close(slave)

    @staticmethod
    def _answer_after_pending(fixture, seen):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            pending = fixture.native("approval.list")["approvals"]
            if pending:
                seen.append(pending[0])
                fixture.native("approval.decide", id=pending[0]["id"],
                               decision="approve", by="dashboard")
                return
            time.sleep(.05)

    def test_commands_errors_and_literal_slash(self):
        def scenario(fixture):
            done = run_chat(fixture, [
                "/help", "/model", "/model missing", "//not a command",
                "/frob", "/title x", "/quit"], "--model", "fake")
            self.assertEqual(done.returncode, 0)
            self.assertIn("/resume ID", done.stdout)
            self.assertIn("/fork", done.stdout)
            self.assertIn("fake  (current)", done.stdout)
            self.assertIn("! the gateway has no model missing", done.stdout)
            self.assertIn("echo: /not a command", done.stdout)
            self.assertIn("unknown command", done.stdout)
            self.assertIn("title set", done.stdout)
        self.each(scenario)

    def test_unreachable_gateway_and_default_socket(self):
        with tempfile.TemporaryDirectory(prefix="mn-", dir="/tmp") as directory:
            done = run_chat(type("F", (), {"socket": os.path.join(directory, "s")})(), [], "--list")
            self.assertEqual(done.returncode, 1)
            self.assertIn("cannot reach the gateway", done.stderr)


def free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class WebTests(unittest.TestCase):
    """The C chat's read-only web UI (/web): OTP gate, shared conversation."""

    def start_chat(self, fixture, port, *options):
        env = dict(os.environ)
        env["MOIRAI_PATH"] = str(fixture.root / "chat-client")
        proc = subprocess.Popen(
            [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket,
             "--model", "fake", *options],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=ROOT, env=env)
        lines = []

        def reader():
            for line in proc.stdout:
                lines.append(line.rstrip())

        threading.Thread(target=reader, daemon=True).start()

        def wait_for(pattern, timeout=20):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                for line in lines:
                    match = re.search(pattern, line)
                    if match:
                        return match
                time.sleep(0.05)
            raise AssertionError(f"timed out waiting for {pattern!r}; got {lines}")

        return proc, wait_for

    def stop_chat(self, proc, wait_for):
        try:
            if proc.poll() is None:
                proc.stdin.write("/quit\n")
                proc.stdin.flush()
                proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
        finally:
            proc.stdin.close()
            proc.stdout.close()
            proc.stderr.close()

    def test_web_default_port_and_bad_arguments(self):
        fixture = GatewayFixture("c", {})
        try:
            port, other = free_port(), free_port()
            done = run_chat(fixture, [
                "/web", "/web off", f"/web {port}", f"/web {other}", "/web abc",
                "/web 99999", "/web 0", "/web off", "/web off", "/quit"],
                "--model", "fake")
            self.assertEqual(done.returncode, 0)
            self.assertIn("web UI: http://127.0.0.1:28888/", done.stdout)
            self.assertIn("web UI: http://127.0.0.1:%d/" % port, done.stdout)
            self.assertRegex(done.stdout, r"OTP: \d{6} \(expires in 10 minutes, single use\)")
            self.assertIn("! web UI is already running", done.stdout)
            self.assertEqual(done.stdout.count("! /web takes a port number (1-65535) or off"), 3)
            self.assertIn("web UI stopped", done.stdout)
            self.assertIn("! web UI is not running", done.stdout)
        finally:
            fixture.close()

    def test_web_otp_is_single_use_and_state_shows_the_session(self):
        fixture = GatewayFixture("c", {})
        try:
            port = free_port()
            proc, wait_for = self.start_chat(fixture, port)
            try:
                wait_for(r"gateway socket")
                proc.stdin.write(f"/web {port}\n")
                proc.stdin.flush()
                otp = wait_for(r"OTP: (\d{6})").group(1)
                base = f"http://127.0.0.1:{port}"
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    urllib.request.urlopen(base + "/api/state", timeout=5)
                self.assertEqual(raised.exception.code, 401)
                cookies = http.cookiejar.CookieJar()
                opener = urllib.request.build_opener(
                    urllib.request.HTTPCookieProcessor(cookies))
                opener.open(urllib.request.Request(
                    base + "/auth", data=b"otp=000000", method="POST"), timeout=5)
                self.assertEqual(len(cookies), 0)
                page = opener.open(urllib.request.Request(
                    base + "/auth", data=f"otp={otp}".encode(), method="POST"),
                    timeout=5).read().decode()
                self.assertIn('id="log"', page)
                self.assertEqual(len(cookies), 1)
                state = json.loads(opener.open(base + "/api/state", timeout=5).read())
                self.assertEqual((state["model"], state["busy"], state["web_port"]),
                                 ("fake", False, port))
                # The consumed OTP must not log in a second time.
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    opener.open(urllib.request.Request(
                        base + "/auth", data=f"otp={otp}".encode(), method="POST"),
                        timeout=5)
                self.assertEqual(raised.exception.code, 403)
                proc.stdin.write("/web off\n")
                proc.stdin.flush()
                wait_for(r"web UI stopped")
                with self.assertRaises(OSError):
                    urllib.request.urlopen(base + "/", timeout=3)
            finally:
                self.stop_chat(proc, wait_for)
        finally:
            fixture.close()

    def test_web_history_and_live_transcript_respect_hidden_reasoning(self):
        fixture = GatewayFixture("c", {"FAKE_MOIRAE_MUSE_CALLS": "[]"}, chat_template="muse-glimmer-1.5-30b")
        self.addCleanup(fixture.close)
        for options in ((), ("--hide-reasoning",)):
            with self.subTest(options=options):
                port = free_port()
                proc, wait_for = self.start_chat(fixture, port, *options)
                try:
                    proc.stdin.write(f"/web {port}\nquestion\n")
                    proc.stdin.flush()
                    otp = wait_for(r"OTP: (\d{6})").group(1)
                    wait_for(r"Checking\.")
                    base = f"http://127.0.0.1:{port}"
                    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
                    opener.open(base + "/auth", data=f"otp={otp}".encode(), timeout=5).close()
                    history = json.loads(opener.open(base + "/api/history", timeout=5).read())
                    transcript = json.loads(opener.open(base + "/api/transcript", timeout=5).read())
                    expected = {"role": "assistant", "content": "Checking."}
                    if not options:
                        expected["reasoning"] = "Planning."
                    self.assertEqual(history["messages"][-1], expected)
                    self.assertEqual("".join(e["text"] for e in transcript if e["kind"] == "reasoning"),
                                     expected.get("reasoning", ""))
                    self.assertEqual("".join(e["text"] for e in transcript if e["kind"] == "text"), "Checking.")
                finally:
                    self.stop_chat(proc, wait_for)

    def test_web_mirrors_the_shared_conversation(self):
        fixture = GatewayFixture("c", {})
        try:
            port = free_port()
            proc, wait_for = self.start_chat(fixture, port)
            try:
                wait_for(r"gateway socket")
                proc.stdin.write(f"/web {port}\n")
                proc.stdin.flush()
                otp = wait_for(r"OTP: (\d{6})").group(1)
                base = f"http://127.0.0.1:{port}"
                cookies = http.cookiejar.CookieJar()
                opener = urllib.request.build_opener(
                    urllib.request.HTTPCookieProcessor(cookies))
                opener.open(urllib.request.Request(
                    base + "/auth", data=f"otp={otp}".encode(), method="POST"), timeout=5)
                proc.stdin.write("hello web\n")
                proc.stdin.flush()
                wait_for(r"echo: hello web")
                time.sleep(0.5)
                history = json.loads(opener.open(base + "/api/history", timeout=5).read())
                self.assertEqual(len(history["messages"]), 2)
                self.assertEqual(history["messages"][0]["content"], "hello web")
                transcript = json.loads(
                    opener.open(base + "/api/transcript", timeout=5).read())
                self.assertIn("echo: hello web",
                              "".join(event["text"] for event in transcript))
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                connection.request("GET", "/api/events", headers={
                    "Cookie": "; ".join(f"{c.name}={c.value}" for c in cookies)})
                response = connection.getresponse()
                self.assertEqual((response.status, response.getheader("Content-Type")),
                                 (200, "text/event-stream"))
                self.assertIn("hello web", response.read1(4096).decode(errors="replace"))
                connection.close()
            finally:
                self.stop_chat(proc, wait_for)
        finally:
            fixture.close()


class InstalledCChatTests(unittest.TestCase):
    def test_install_client_installs_a_native_binary_and_uninstalls_it(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "prefix"
            subprocess.run(["make", "install-client", "PREFIX=%s" % prefix],
                           cwd=ROOT, check=True, capture_output=True)
            program = prefix / "bin" / "moirai-chat"
            self.assertTrue(program.is_file())
            self.assertTrue(os.access(program, os.X_OK))
            done = subprocess.run([str(program), "--help"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0)
            self.assertFalse((prefix / "lib" / "moirai-chat").exists())
            subprocess.run(["make", "uninstall", "PREFIX=%s" % prefix],
                           cwd=ROOT, check=True, capture_output=True)
            self.assertFalse(program.exists())


if __name__ == "__main__":
    unittest.main()
