"""Approvals a client asks the gateway to relay (moirai/approvals.py, src/approvals.c), against both gateways."""
import os
import threading
import time
import unittest

from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = tuple(os.environ.get("TEST_IMPLEMENTATIONS", "python,c").split(","))
CONVERSATION = "00000000000000AB"


def ask(fixture, **fields):
    """Opens an approval request; returns its exchange (kept open: closing it withdraws the question) and the first frame."""
    fields = dict({"conversation": CONVERSATION, "tool": "run_command", "summary": "run: make test",
                   "detail": "", "can_suspend": True}, **fields)
    exchange = fixture.stream("approval.request", **fields)
    fixture.exchanges.append(exchange)
    return exchange, exchange.frame()


def pending(fixture, **fields):
    exchange, frame = ask(fixture, **fields)
    assert frame["event"] == "pending", frame
    return exchange, frame["approval"]


def decide(fixture, entry, decision, by=None):
    fields = {"id": entry["id"], "decision": decision}
    if by is not None:
        fields["by"] = by
    return fixture.native("approval.decide", **fields)


def listed(fixture):
    return fixture.native("approval.list")["approvals"]


class ApprovalTests(unittest.TestCase):
    def each(self, scenario, env=None):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, env or {})
                fixture.exchanges = []
                try:
                    scenario(fixture)
                finally:
                    for exchange in fixture.exchanges:
                        exchange.close()
                    fixture.close()

    def test_a_question_is_listed_answered_and_read_by_the_client(self):
        def scenario(fixture):
            exchange, entry = pending(fixture, detail="--- a\n+++ b")
            self.assertEqual((entry["state"], entry["conversation"]), ("pending", CONVERSATION))
            self.assertEqual(len(entry["id"]), 16)
            self.assertEqual(listed(fixture), [entry])
            reply = decide(fixture, entry, "approve", "dashboard")
            self.assertTrue(reply["ok"], reply)
            self.assertEqual((reply["approval"]["state"], reply["approval"]["by"]), ("approved", "dashboard"))
            frame = exchange.frame()
            self.assertEqual((frame["event"], frame["approval"]["state"], frame["approval"]["by"]),
                             ("decided", "approved", "dashboard"))
            self.assertIsNone(exchange.frame())
            self.assertEqual(listed(fixture), [])
        self.each(scenario)

    def test_the_first_answer_wins_and_a_client_can_take_its_question_back(self):
        def scenario(fixture):
            _, entry = pending(fixture)
            self.assertEqual(decide(fixture, entry, "deny")["approval"]["state"], "denied")
            reply = decide(fixture, entry, "approve")
            self.assertEqual((reply["ok"], reply["error"]["code"], reply["error"]["approval"]["state"]),
                             (False, "conflict", "denied"))
            other_exchange, other = pending(fixture)
            self.assertEqual(decide(fixture, other, "withdraw", "terminal")["approval"]["state"], "withdrawn")
            self.assertEqual(other_exchange.frame()["approval"]["state"], "withdrawn")
        self.each(scenario)

    def test_suspend_is_an_answer_only_for_a_call_that_allows_it(self):
        def scenario(fixture):
            _, plain = pending(fixture, can_suspend=False)
            self.assertEqual(decide(fixture, plain, "suspend")["error"]["code"], "invalid_request")
            _, entry = pending(fixture, can_suspend=True)
            self.assertEqual(decide(fixture, entry, "suspend")["approval"]["state"], "suspend")
        self.each(scenario)

    def test_the_request_returns_as_soon_as_the_answer_comes(self):
        def scenario(fixture):
            exchange, entry = pending(fixture)
            threading.Timer(0.5, decide, (fixture, entry, "approve")).start()
            started = time.monotonic()
            self.assertTrue(exchange.wait(20))
            frame = exchange.frame()
            self.assertEqual((frame["event"], frame["approval"]["state"]), ("decided", "approved"))
            self.assertLess(time.monotonic() - started, 10)
            quiet, _ = pending(fixture)
            self.assertFalse(quiet.wait(1))    # and one nobody answers just stays pending
        self.each(scenario)

    def test_a_question_whose_client_goes_away_is_withdrawn(self):
        def scenario(fixture):
            exchange, entry = pending(fixture)
            exchange.close()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and listed(fixture):
                time.sleep(0.2)
            self.assertEqual(listed(fixture), [])
            reply = decide(fixture, entry, "approve")
            self.assertEqual((reply["ok"], reply["error"]["code"], reply["error"]["approval"]["state"]),
                             (False, "conflict", "withdrawn"))
        self.each(scenario)

    def test_bad_requests_and_limits(self):
        def scenario(fixture):
            for fields in ({"conversation": "nope"}, {"tool": ""}, {"summary": "  "}, {"tool": "x" * 65},
                           {"summary": 5}):
                frame = ask(fixture, **fields)[1]
                self.assertEqual((frame["event"], frame["error"]["code"]), ("error", "invalid_request"), fields)
            incomplete = fixture.stream("approval.request", tool="x")
            fixture.exchanges.append(incomplete)
            frame = incomplete.frame()
            self.assertEqual((frame["event"], frame["error"]["code"]), ("error", "invalid_request"))
            missing = "0123456789ABCDEF"
            self.assertEqual(decide(fixture, {"id": missing}, "approve")["error"]["code"], "not_found")
            _, entry = pending(fixture)
            self.assertEqual(decide(fixture, entry, "maybe")["error"]["code"], "invalid_request")
            _, long = pending(fixture, summary="é" * 5000, detail="d" * 20000)
            self.assertLessEqual(len(long["summary"].encode()), 2000)
            self.assertLessEqual(len(long["detail"].encode()), 8000)
            for _ in range(70):
                frame = ask(fixture)[1]
                if frame["event"] == "error":
                    break
            self.assertEqual((frame["event"], frame["error"]["code"]), ("error", "queue_full"))
        self.each(scenario)

    def test_the_events_stream_carries_the_question_and_the_answer(self):
        def scenario(fixture):
            events = fixture.stream("events.subscribe", conversation=CONVERSATION)
            fixture.exchanges.append(events)
            self.assertEqual(events.frame()["event"], "subscribed")
            _, entry = pending(fixture, detail="a diff")
            decide(fixture, entry, "deny", "dashboard")
            seen = []
            while len(seen) < 2 and events.wait(15):
                frame = events.frame()
                self.assertEqual(frame["event"], "gateway")
                seen.append(frame)
            self.assertEqual([(e["type"], e["approval"]) for e in seen],
                             [("approval_request", entry["id"]), ("approval_decided", entry["id"])])
            self.assertEqual((seen[0]["summary"], seen[0]["detail"], seen[0]["can_suspend"]),
                             ("run: make test", "a diff", True))
            self.assertEqual((seen[1]["state"], seen[1]["by"]), ("denied", "dashboard"))
        self.each(scenario)


if __name__ == "__main__":
    unittest.main()
