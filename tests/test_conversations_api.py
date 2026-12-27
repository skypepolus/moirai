"""The conversation list and reader (`conversation.list`, `conversation.get`) are the same in both gateways."""
import json
import time
import unittest

from tests.test_parity import GatewayFixture

IMPLEMENTATIONS = ("python", "c")


def converse(fixture, text, session="new"):
    """One managed turn, then the conversation is released; returns its ID."""
    result = fixture.run({"messages": [{"role": "user", "content": text}], "moirai_session_id": session})
    assert result["status"] == 200, result
    session = result["body"]["moirai_session_id"]
    fixture.release(session)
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
        self.assertEqual(self.both(lambda fixture: fixture.native("conversation.list")),
                         {"ok": True, "conversations": []})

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
            listing = fixture.native("conversation.list")["conversations"]
            one = fixture.native("conversation.get", id=first.lower())
            return self.labelled({
                "listing": [self.without_times(item) for item in listing],
                "one": self.without_times(one),
                "missing": fixture.native("conversation.get", id="0000000000000000")["error"]["code"],
                "invalid": fixture.native("conversation.get", id="not-an-id")["error"]["code"]}, names)
        result = self.both(scenario)
        self.assertEqual([item["id"] for item in result["listing"]], ["SECOND", "FIRST"])    # newest first
        self.assertEqual([item["title"] for item in result["listing"]], ["second chat", "hello there friend"])
        self.assertEqual([item["messages"] for item in result["listing"]], [4, 2])
        self.assertEqual({item["model"] for item in result["listing"]}, {"fake"})
        self.assertTrue(all(item["status"] == "clean" and item["active"] is False for item in result["listing"]))
        self.assertTrue(result["one"]["ok"])
        self.assertEqual(result["one"]["messages"], [
            {"role": "user", "content": "  hello\n  there   friend  "},
            {"role": "assistant", "content": "echo:   hello\n  there   friend  "}])
        self.assertEqual(result["one"]["id"], "FIRST")
        self.assertEqual((result["missing"], result["invalid"]), ("not_found", "invalid_request"))

    def test_the_open_conversation_is_marked_active_and_the_limit_is_kept(self):
        def scenario(fixture):
            for number in range(3):
                converse(fixture, "chat %d" % number)
            time.sleep(0.01)
            reply = fixture.run({"messages": [{"role": "user", "content": "open"}], "moirai_session_id": "new"})
            open_id = reply["body"]["moirai_session_id"]
            listing = fixture.native("conversation.list")["conversations"]
            return {"active": [item["id"] == open_id for item in listing if item["active"]],
                    "newest_is_open": listing[0]["id"] == open_id, "count": len(listing),
                    "limited": len(fixture.native("conversation.list", limit=2)["conversations"]),
                    "clamped": len(fixture.native("conversation.list", limit=0)["conversations"]),
                    "detail_active": fixture.native("conversation.get", id=open_id)["active"]}
        self.assertEqual(self.both(scenario), {"active": [True], "newest_is_open": True, "count": 4, "limited": 2,
                                                "clamped": 1, "detail_active": True})


if __name__ == "__main__":
    unittest.main()
