"""Approvals a client asks the gateway to relay (moirai/approvals.py, src/approvals.c), against both gateways."""
import json
import os
import threading
import time
import unittest
import urllib.error
import urllib.request

from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = tuple(os.environ.get("TEST_IMPLEMENTATIONS", "python,c").split(","))
CONVERSATION = "00000000000000AB"


def call(fixture, method, path, body=None, headers=None):
    request = urllib.request.Request(
        fixture.url + path, None if body is None else json.dumps(body).encode(),
        dict({"Content-Type": "application/json"}, **(headers or {})), method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        data = error.read()
        return error.code, json.loads(data) if data else {}


def ask(fixture, **fields):
    body = dict({"conversation": CONVERSATION, "tool": "run_command", "summary": "run: make test",
                 "detail": "", "can_suspend": True}, **fields)
    return call(fixture, "POST", "/v1/moirai/approvals", body)


class ApprovalTests(unittest.TestCase):
    def each(self, scenario, env=None):
        for implementation in IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                fixture = GatewayFixture(implementation, env or {})
                try:
                    scenario(fixture)
                finally:
                    fixture.close()

    def test_a_question_is_listed_answered_and_read_by_the_client(self):
        def scenario(fixture):
            status, entry = ask(fixture, detail="--- a\n+++ b")
            self.assertEqual((status, entry["state"], entry["conversation"]), (201, "pending", CONVERSATION))
            self.assertEqual(len(entry["id"]), 16)
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals")[1]["approvals"], [entry])
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals/" + entry["id"])[1]["state"], "pending")
            status, decided = call(fixture, "POST", "/v1/moirai/approvals/" + entry["id"],
                                   {"decision": "approve", "by": "dashboard"})
            self.assertEqual((status, decided["state"], decided["by"]), (200, "approved", "dashboard"))
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals/" + entry["id"])[1]["state"], "approved")
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals")[1]["approvals"], [])
        self.each(scenario)

    def test_the_first_answer_wins_and_a_client_can_take_its_question_back(self):
        def scenario(fixture):
            _, entry = ask(fixture)
            path = "/v1/moirai/approvals/" + entry["id"]
            self.assertEqual(call(fixture, "POST", path, {"decision": "deny"})[1]["state"], "denied")
            status, body = call(fixture, "POST", path, {"decision": "approve"})
            self.assertEqual((status, body["approval"]["state"]), (409, "denied"))
            _, other = ask(fixture)
            self.assertEqual(call(fixture, "POST", "/v1/moirai/approvals/" + other["id"],
                                  {"decision": "withdraw", "by": "terminal"})[1]["state"], "withdrawn")
        self.each(scenario)

    def test_suspend_is_an_answer_only_for_a_call_that_allows_it(self):
        def scenario(fixture):
            _, plain = ask(fixture, can_suspend=False)
            self.assertEqual(call(fixture, "POST", "/v1/moirai/approvals/" + plain["id"], {"decision": "suspend"})[0], 400)
            _, entry = ask(fixture, can_suspend=True)
            self.assertEqual(call(fixture, "POST", "/v1/moirai/approvals/" + entry["id"],
                                  {"decision": "suspend"})[1]["state"], "suspend")
        self.each(scenario)

    def test_a_poll_returns_as_soon_as_the_answer_comes(self):
        def scenario(fixture):
            _, entry = ask(fixture)
            threading.Timer(0.5, call, (fixture, "POST", "/v1/moirai/approvals/" + entry["id"],
                                        {"decision": "approve"})).start()
            started = time.monotonic()
            status, body = call(fixture, "GET", "/v1/moirai/approvals/%s?wait=20" % entry["id"])
            self.assertEqual((status, body["state"]), (200, "approved"))
            self.assertLess(time.monotonic() - started, 10)
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals/%s?wait=1" % ask(fixture)[1]["id"])[1]["state"],
                             "pending")    # and a wait with no answer ends as pending
        self.each(scenario)

    def test_a_question_nobody_polls_for_is_abandoned(self):
        def scenario(fixture):
            _, entry = ask(fixture)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and call(fixture, "GET", "/v1/moirai/approvals")[1]["approvals"]:
                time.sleep(0.2)
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals")[1]["approvals"], [])
            status, body = call(fixture, "POST", "/v1/moirai/approvals/" + entry["id"], {"decision": "approve"})
            self.assertEqual((status, body["approval"]["state"]), (409, "abandoned"))
        self.each(scenario, {"MOIRAI_APPROVAL_ABANDON_SECONDS": "1"})

    def test_bad_requests_and_limits(self):
        def scenario(fixture):
            for fields in ({"conversation": "nope"}, {"tool": ""}, {"summary": "  "}, {"tool": "x" * 65},
                           {"summary": 5}):
                self.assertEqual(ask(fixture, **fields)[0], 400, fields)
            self.assertEqual(call(fixture, "POST", "/v1/moirai/approvals", {"tool": "x"})[0], 400)
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals/0123456789ABCDEF")[0], 404)
            self.assertEqual(call(fixture, "POST", "/v1/moirai/approvals/0123456789ABCDEF", {"decision": "approve"})[0], 404)
            _, entry = ask(fixture)
            self.assertEqual(call(fixture, "POST", "/v1/moirai/approvals/" + entry["id"], {"decision": "maybe"})[0], 400)
            _, long = ask(fixture, summary="é" * 5000, detail="d" * 20000)
            self.assertLessEqual(len(long["summary"].encode()), 2000)
            self.assertLessEqual(len(long["detail"].encode()), 8000)
            for _ in range(70):
                status, _ = ask(fixture)
                if status == 429:
                    break
            self.assertEqual(status, 429)
        self.each(scenario)

    def test_a_web_page_is_refused(self):
        def scenario(fixture):
            _, entry = ask(fixture)
            for method, path, body in (("GET", "/v1/moirai/approvals", None),
                                       ("POST", "/v1/moirai/approvals/" + entry["id"], {"decision": "approve"}),
                                       ("POST", "/v1/moirai/approvals", {"conversation": CONVERSATION, "tool": "t",
                                                                        "summary": "s"})):
                self.assertEqual(call(fixture, method, path, body, {"Origin": "http://evil.example"})[0], 403)
            self.assertEqual(call(fixture, "GET", "/v1/moirai/approvals/" + entry["id"])[1]["state"], "pending")
        self.each(scenario)

    def test_the_events_stream_carries_the_question_and_the_answer(self):
        def scenario(fixture):
            seen, ready = [], threading.Event()

            def follow():
                with urllib.request.urlopen(fixture.url + "/v1/moirai/events?conversation=" + CONVERSATION,
                                            timeout=30) as events:
                    ready.set()
                    kind = None
                    for raw in events:
                        line = raw.decode().strip()
                        if line.startswith("event:"):
                            kind = line[6:].strip()
                        elif line.startswith("data:") and kind in ("approval_request", "approval_decided"):
                            seen.append(json.loads(line[5:]))
                            if len(seen) == 2:
                                return
            thread = threading.Thread(target=follow, daemon=True)
            thread.start()
            ready.wait(10)
            time.sleep(0.5)
            _, entry = ask(fixture, detail="a diff")
            call(fixture, "POST", "/v1/moirai/approvals/" + entry["id"], {"decision": "deny", "by": "dashboard"})
            thread.join(15)
            self.assertEqual([(e["type"], e["approval"]) for e in seen],
                             [("approval_request", entry["id"]), ("approval_decided", entry["id"])])
            self.assertEqual((seen[0]["summary"], seen[0]["detail"], seen[0]["can_suspend"]),
                             ("run: make test", "a diff", True))
            self.assertEqual((seen[1]["state"], seen[1]["by"]), ("denied", "dashboard"))
        self.each(scenario)


if __name__ == "__main__":
    unittest.main()
