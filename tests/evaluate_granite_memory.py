"""Exercise managed Granite history through independent extractive verification.

Run from moirai with local Granite, MiniLM, and extractive-QA model assets.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moirai.coordinator import Coordinator


CASES = [
    ("exact_recall", "The database migration codename is Juniper Lantern.",
     "Search our earlier conversation: what was the database migration codename?",
     "Juniper Lantern"),
    ("missing_attribute", "The database migration codename is Juniper Lantern.",
     "Search our earlier conversation: when is the database migration deadline?",
     None),
    ("paraphrased_recall", "The notification stream uses WebSocket.",
     "Search our earlier conversation: what protocol did we choose for notifications?",
     "WebSocket"),
    ("unrelated_missing", "The database migration codename is Juniper Lantern.",
     "Search our earlier conversation: what was the secret comet called?",
     None),
]


def config(project):
    build = project / "moirae/build/granite-4.0-h-small"
    return {
        "granite": {
            "chat_template": "granite-4.0-h-small",
            "session_create": [str(build / "granite_h_session_create")],
            "backend": [str(build / "q4_k_m/granite_h_backend")],
            "input_frontend": [str(build / "granite_h_input_frontend")],
            "output_frontend": [str(build / "granite_h_output_frontend")],
            "shutdown": [str(build / "granite_h_shutdown")],
        },
    }


def output(events):
    return "".join(value for kind, value in events if kind == "text")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--embedding-bin", type=Path, required=True)
    parser.add_argument("--embedding-weights", type=Path, required=True)
    parser.add_argument("--evidence-model", type=Path, required=True)
    parser.add_argument("--evidence-bin", type=Path, required=True)
    parser.add_argument("--evidence-weights", type=Path, required=True)
    parser.add_argument("--project", type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument("--compaction-tokenizer", type=Path)
    parser.add_argument("--compaction-context-tokens", type=int)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    project = args.project.resolve()
    real_home = Path.home()
    os.chdir(project / "moirae")
    models = config(project)
    models["granite"]["history_memory"] = {
        "model_dir": str(args.embedding_model.expanduser().resolve()),
        "provider": "native",
        "native_bin": str(args.embedding_bin.expanduser().resolve()),
        "native_weights": str(args.embedding_weights.expanduser().resolve()),
        "evidence_model_dir": str(args.evidence_model.expanduser().resolve()),
        "evidence_native_bin": str(args.evidence_bin.expanduser().resolve()),
        "evidence_native_weights": str(args.evidence_weights.expanduser().resolve()),
        "evidence_null_margin": 1.0,
    }
    if args.compaction_tokenizer:
        if args.compaction_context_tokens is None:
            parser.error("--compaction-context-tokens is required with compaction")
        models["granite"]["compaction"] = {
            "tokenizer": str(args.compaction_tokenizer.expanduser().resolve()),
            "context_tokens": args.compaction_context_tokens,
            "reserve_tokens": 128,
            "recent_messages": 2,
            "summary_max_chars": 12000,
        }
    report = []
    with tempfile.TemporaryDirectory(prefix="moirai-granite-eval-", dir="/tmp") as name:
        os.environ["HOME"] = name
        os.environ["MOIRAE_QWEN_MAX_GEN_TOKENS"] = "256"
        home = Path(name)
        local_bin = home / ".moirae/bin"
        local_bin.mkdir(parents=True)
        (local_bin / "granite-4.0-h-small").symlink_to(
            real_home / ".moirae/bin/granite-4.0-h-small")
        root = home / ".moirai/session"
        root.mkdir(parents=True, mode=0o700)
        selected = set(args.case or [case[0] for case in CASES])
        for label, fact, question, expected in CASES:
            if label not in selected:
                continue
            if models["granite"].get("compaction"):
                fact += " " + ("This statement describes the database migration decision. " * 40)
            coordinator = Coordinator(models, session_root=str(home / ".moirae/session"),
                                      ready_timeout=300, reply_timeout=300,
                                      ownership_root=str(root))
            session_id = None
            try:
                first = list(coordinator.generate("granite", [("user", fact)], "new"))
                session_id = next(value for kind, value in first if kind == "session")
                reply = list(coordinator.generate(
                    "granite", [("user", question)], session_id))
                answer = output(reply)
                warnings = [value for kind, value in reply if kind == "warning"]
                conversation_path = root / session_id / "conversation.json"
                conversation = json.loads(conversation_path.read_text(encoding="utf-8"))
                tool_events = conversation["messages"][-1].get("tool_events", [])
                expected_pass = (expected.lower() in answer.lower()
                                 if expected is not None else
                                 answer == "I could not find that information in the "
                                           "conversation history.")
                report.append({"case": label, "answer": answer, "expected": expected,
                               "passed": expected_pass, "warnings": warnings,
                               "tool_events": tool_events,
                               "canonical_message_count": len(conversation["messages"]),
                               "canonical_contains_summary": any(
                                   "Earlier conversation summary" in message["content"]
                                   for message in conversation["messages"])})
            finally:
                coordinator.close()
    result = {"passed": sum(item["passed"] for item in report),
              "total": len(report), "cases": report}
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
