"""The native C `moirai-chat` MVP against both gateways."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.test_parity import GatewayFixture, ROOT


def run_chat(fixture, lines, *args):
    return subprocess.run(
        [str(ROOT / "build" / "moirai-chat"), "--socket", fixture.socket, *args],
        input="".join(line + "\n" for line in lines),
        capture_output=True, text=True, cwd=ROOT, timeout=60)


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

    def test_commands_errors_and_literal_slash(self):
        def scenario(fixture):
            done = run_chat(fixture, [
                "/help", "/model", "/model missing", "//not a command",
                "/frob", "/title x", "/quit"], "--model", "fake")
            self.assertEqual(done.returncode, 0)
            self.assertIn("/resume ID", done.stdout)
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
