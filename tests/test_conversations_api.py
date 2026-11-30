"""The conversation list and reader (GET /v1/moirai/conversations[/<ID>]) are the same in both gateways."""
import json
import time
import unittest
import urllib.error
import urllib.request

from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = ("python", "c")


def get(fixture, path, headers=None):
    request = urllib.request.Request(fixture.url + path, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def converse(fixture, text, session="new"):
    """One managed turn, then the conversation is released; returns its ID."""
    result = fixture.run({"messages": [{"role": "user", "content": text}], "moirai_session_id": session})
    assert result["status"] == 200, result
    session = result["body"]["moirai_session_id"]
    request = urllib.request.Request(fixture.url + "/v1/moirai/sessions/%s/release" % session, b"{}",
                                     {"Content-Type": "application/json"})
    urllib.request.urlopen(request).close()
    return session


class ConversationApiTests(unittest.TestCase):
    def both(self, scenario):
        """Runs `scenario(fixture)` on each gateway and returns the results, which must be alike."""
        results = []
        for implementation in IMPLEMENTATIONS:
            fixture = GatewayFixture(implementation)
            try:
                results.append(scenario(fixture))
            finally:
                fixture.close()
        for other in results[1:]:
            self.assertEqual(other, results[0])
        return results[0]

    @staticmethod
    def without_times(item):
        return {key: value for key, value in item.items() if key != "modified"}

    def test_no_conversations_is_an_empty_list(self):
        self.assertEqual(self.both(lambda fixture: get(fixture, "/v1/moirai/conversations")),
                         (200, {"conversations": []}))

    @staticmethod
    def labelled(value, names):
        """`value` (JSON) with each conversation ID replaced by its name, so two gateways' random IDs can be compared."""
        text = json.dumps(value)
        for session, name in names.items():
            text = text.replace(session, name)
        return json.loads(text)

    def test_a_conversation_is_listed_and_can_be_read(self):
        def scenario(fixture):
            first = converse(fixture, "  hello\n  there   friend  ")
            second = converse(fixture, "second chat")
            converse(fixture, "second turn", second)
            names = {first: "FIRST", second: "SECOND"}
            listing = get(fixture, "/v1/moirai/conversations")[1]["conversations"]
            one = get(fixture, "/v1/moirai/conversations/" + first.lower())
            return self.labelled({
                "listing": [self.without_times(item) for item in listing],
                "one": [one[0], self.without_times(one[1])],
                "missing": get(fixture, "/v1/moirai/conversations/0000000000000000")[0],
                "invalid": get(fixture, "/v1/moirai/conversations/not-an-id")[0]}, names)
        result = self.both(scenario)
        self.assertEqual([item["id"] for item in result["listing"]], ["SECOND", "FIRST"])    # newest first
        self.assertEqual([item["title"] for item in result["listing"]], ["second chat", "hello there friend"])
        self.assertEqual([item["messages"] for item in result["listing"]], [4, 2])
        self.assertEqual({item["model"] for item in result["listing"]}, {"fake"})
        self.assertTrue(all(item["status"] == "clean" and item["active"] is False for item in result["listing"]))
        self.assertEqual(result["one"][1]["messages"], [
            {"role": "user", "content": "  hello\n  there   friend  "},
            {"role": "assistant", "content": "echo:   hello\n  there   friend  "}])
        self.assertEqual(result["one"][1]["id"], "FIRST")
        self.assertEqual((result["missing"], result["invalid"]), (404, 404))

    def test_the_open_conversation_is_marked_active_and_the_limit_is_kept(self):
        def scenario(fixture):
            for number in range(3):
                converse(fixture, "chat %d" % number)
            time.sleep(0.01)
            reply = fixture.run({"messages": [{"role": "user", "content": "open"}], "moirai_session_id": "new"})
            open_id = reply["body"]["moirai_session_id"]
            listing = get(fixture, "/v1/moirai/conversations")[1]["conversations"]
            return {"active": [item["id"] == open_id for item in listing if item["active"]],
                    "newest_is_open": listing[0]["id"] == open_id, "count": len(listing),
                    "limited": len(get(fixture, "/v1/moirai/conversations?limit=2")[1]["conversations"]),
                    "clamped": len(get(fixture, "/v1/moirai/conversations?limit=0")[1]["conversations"]),
                    "detail_active": get(fixture, "/v1/moirai/conversations/" + open_id)[1]["active"]}
        self.assertEqual(self.both(scenario), {"active": [True], "newest_is_open": True, "count": 4, "limited": 2,
                                                "clamped": 1, "detail_active": True})

    def test_a_browser_page_is_refused(self):
        def scenario(fixture):
            converse(fixture, "private")
            return (get(fixture, "/v1/moirai/conversations", {"Origin": "http://evil.example"})[0],
                    get(fixture, "/v1/moirai/conversations/0000000000000000", {"Origin": "http://evil.example"})[0],
                    get(fixture, "/v1/moirai/conversations")[0])
        self.assertEqual(self.both(scenario), (403, 403, 200))


if __name__ == "__main__":
    unittest.main()
