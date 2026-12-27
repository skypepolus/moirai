"""The dashboard's code (ananke/tools/dashboard) against both gateways' native sockets, with the fake engine.

A question asked through the chat's native client is seen, listed and answered through the dashboard's, and the dashboard's
feed shows it as it happens. Skipped when the ananke checkout is not beside this one."""
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from moirai.native_client import NativeClient
from tests.test_parity import GatewayFixture

ANANKE = Path(__file__).resolve().parents[2] / "ananke" / "tools"
IMPLEMENTATIONS = ("python", "c")


def wait_for(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@unittest.skipUnless(ANANKE.is_dir(), "the ananke checkout is not beside this one")
class DashboardSocketTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ANANKE))
        self.addCleanup(sys.path.remove, str(ANANKE))
        from dashboard import tools
        self.tools = tools

    def test_a_question_is_seen_listed_and_answered_through_the_socket(self):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, native=True)
                self.addCleanup(fixture.close)
                target = "unix:" + fixture.socket
                feed = self.tools.ToolFeed(target)
                feed.start()
                self.addCleanup(feed.stop)
                self.assertTrue(wait_for(lambda: feed.snapshot()[1] == "connected"), feed.snapshot()[1])
                client = NativeClient(fixture.socket)
                asked = client.ask_approval("A" * 16, "run_command", "run: make test", "the detail", True)
                self.assertTrue(wait_for(lambda: [i["id"] for i in feed.pending()] == [asked["id"]]))
                [listed] = self.tools.list_approvals(target)
                self.assertEqual((listed["id"], listed["tool"], listed["can_suspend"]), (asked["id"], "run_command", True))
                answer = []
                waiting = threading.Thread(target=lambda: answer.append(client.poll_approval(asked["id"], 10)))
                waiting.start()
                done = self.tools.answer_approval(target, asked["id"], "suspend")
                waiting.join(15)
                self.assertEqual((done["state"], done["by"]), ("suspend", "dashboard"))
                self.assertEqual([item["state"] for item in answer], ["suspend"], "the asking client is told")
                self.assertTrue(wait_for(lambda: feed.pending() == []))
                self.assertEqual([e["type"] for e in feed.snapshot()[0]], ["approval_request", "approval_decided"])
                with self.assertRaisesRegex(self.tools.FeedError, "conflict"):
                    self.tools.answer_approval(target, asked["id"], "deny")
                feed.stop()
                feed.join(5)
                self.assertFalse(feed.is_alive())

    def test_a_gateway_that_is_not_there_is_reported(self):
        fixture = GatewayFixture("python", native=True)
        socket_path = fixture.socket
        fixture.close()
        with self.assertRaises(self.tools.FeedError):
            self.tools.list_approvals("unix:" + socket_path)

    def test_terminal_and_native_dashboard_race_has_one_winner(self):
        if self.tools.native_admin() is None:
            self.skipTest("native dashboard admin is not built")
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, native=True)
                self.addCleanup(fixture.close)
                client = NativeClient(fixture.socket)
                asked = client.ask_approval("A" * 16, "run_command", "run: make", "", False)
                gate = threading.Barrier(2)

                def terminal():
                    gate.wait()
                    return client.answer_approval(asked["id"], "approve")

                def dashboard():
                    gate.wait()
                    try:
                        return self.tools.answer_approval("unix:" + fixture.socket, asked["id"], "deny")
                    except self.tools.FeedError as error:
                        self.assertIn("conflict", str(error))
                        return None

                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(terminal)
                    second = pool.submit(dashboard)
                    terminal_result, dashboard_result = first.result(15), second.result(15)
                observed = client.poll_approval(asked["id"], 10)
                self.assertIn(observed["state"], ("approved", "denied"))
                self.assertEqual(terminal_result["state"], observed["state"])
                if dashboard_result is not None:
                    self.assertEqual(dashboard_result["state"], observed["state"])
                    self.assertEqual(observed["by"], "dashboard")
                else:
                    self.assertEqual(observed["by"], "terminal")


if __name__ == "__main__":
    unittest.main()
