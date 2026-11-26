"""Worker operations used by the C lifecycle state machine."""
from __future__ import annotations

import json
import os
import sys


def main(argv=None):
    action = (argv or sys.argv[1:])[0]
    payload = json.load(sys.stdin)
    if action == "pressure":
        if os.environ.get("MOIRAI_LIFECYCLE_FORCE_PRESSURE"):
            json.dump({"suspend": True}, sys.stdout)
            return 0
        from .pressure import should_suspend
        from .resources import system_memory

        result = should_suspend(
            system_memory(), payload.get("estimated_seconds"),
            payload.get("resumable", True), payload["config"])
        json.dump({"suspend": result}, sys.stdout)
        return 0
    if action == "history":
        if os.environ.get("MOIRAI_LIFECYCLE_FAKE_HISTORY"):
            json.dump({"results": [{"excerpt": "old fact"}],
                       "content_notice": "untrusted"}, sys.stdout)
            return 0
        from .history_memory import search, update_index

        update_index(payload["root"], payload["conversation_id"], payload["config"])
        result = search(payload["root"], payload["conversation_id"],
                        payload["config"], payload["query"])
        json.dump(result, sys.stdout, allow_nan=False)
        return 0
    if action == "compaction-plan":
        from . import compaction

        messages = [tuple(item) for item in payload["messages"]]
        if not compaction.needed(
                payload["config"], payload["template"], messages):
            json.dump({"needed": False}, sys.stdout)
            return 0
        old, recent = compaction.split(payload["config"], messages)
        summary = compaction.summary_messages(
            old, payload["config"]["summary_max_chars"])
        json.dump({
            "needed": True,
            "summary_messages": summary,
            "recent": recent,
        }, sys.stdout)
        return 0
    raise ValueError("unknown lifecycle helper action")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
