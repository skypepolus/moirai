"""Worker operations used by the C lifecycle state machine."""
from __future__ import annotations

import json
import os
import hashlib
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
    if action == "ownership-write":
        from pathlib import Path

        with open(payload["config_path"], encoding="utf-8") as source:
            config = json.load(source)
        cfg = config["models"][payload["model"]]
        identity = json.dumps(cfg, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=True).encode()
        root = os.path.realpath(os.path.expanduser(payload["session_root"]))
        identity = {
            "model": payload["model"],
            "config_hash": hashlib.sha256(identity).hexdigest(),
            "engine_root": root,
        }
        directory = Path(payload["ownership_root"]).expanduser() / payload["conversation_id"]
        conversation_path = directory / "conversation.json"
        conversation = json.loads(conversation_path.read_text())
        encoded_messages = json.dumps(
            conversation["messages"], sort_keys=True, ensure_ascii=True,
            separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded_messages).hexdigest()
        links = conversation.setdefault("links", [])
        conversation["status"] = "active" if payload.get("active", True) else "clean"
        link = next((item for item in links
                     if item["id"] == payload["engine_id"]), None)
        if link is None:
            link = {"id": payload["engine_id"], "identity": identity}
            links.append(link)
        link.update(revision=len(conversation["messages"]), digest=digest)
        temporary = conversation_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(
            conversation, ensure_ascii=True, sort_keys=True))
        os.replace(temporary, conversation_path)
        engine_dir = Path(payload["ownership_root"]).expanduser() / payload["engine_id"]
        engine_dir.mkdir(mode=0o700, exist_ok=True)
        record = dict(identity, version=1, session_id=payload["engine_id"],
                      conversation_id=payload["conversation_id"],
                      status="active" if payload.get("active", True) else "clean",
                      turns=payload["turns"])
        (engine_dir / "session.json").write_text(json.dumps(
            record, ensure_ascii=True, sort_keys=True))
        os.chmod(conversation_path, 0o600)
        os.chmod(engine_dir / "session.json", 0o600)
        json.dump({"digest": digest}, sys.stdout)
        return 0
    if action == "ownership-match":
        from pathlib import Path

        with open(payload["config_path"], encoding="utf-8") as source:
            config = json.load(source)
        cfg = config["models"][payload["model"]]
        identity = json.dumps(cfg, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=True).encode()
        expected = {
            "model": payload["model"],
            "config_hash": hashlib.sha256(identity).hexdigest(),
            "engine_root": os.path.realpath(
                os.path.expanduser(payload["session_root"])),
        }
        path = (Path(payload["ownership_root"]).expanduser() /
                payload["conversation_id"] / "conversation.json")
        conversation = json.loads(path.read_text())
        digest = hashlib.sha256(json.dumps(
            conversation["messages"], sort_keys=True, ensure_ascii=True,
            separators=(",", ":")).encode()).hexdigest()
        revision = len(conversation["messages"])
        match = next((link for link in reversed(conversation["links"])
                      if link["identity"] == expected
                      and link.get("revision") == revision
                      and link.get("digest") == digest), None)
        json.dump({"engine_id": match["id"] if match else None,
                   "status": conversation["status"],
                   "pending": conversation["pending"]}, sys.stdout)
        return 0
    raise ValueError("unknown lifecycle helper action")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
