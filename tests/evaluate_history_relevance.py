"""Evaluate semantic-score filtering on synthetic, answerable and missing memories.

The source for a missing query is the same-topic message, not an answer.
Calibration selects the lowest threshold rejecting every calibration missing
query; the disjoint holdout measures whether it generalizes. This does not
validate a production threshold or test the language model's answers.

Run from the moirai directory with the optional vector dependencies installed:
    python tests/evaluate_history_relevance.py --model-dir /path/to/local/model
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moirai import history_vectors
from moirai.conversation import Conversation


CASES = {
    "calibration": [
        ("The database migration codename is Juniper Lantern.",
         "What did we call the database migration?",
         "When is the database migration deadline?"),
        ("For the Atlas API, retry failed requests after two seconds.",
         "How long is the retry delay for the Atlas API?",
         "What is the Atlas API authentication method?"),
        ("The inventory service stores its records in PostgreSQL.",
         "Which database does the inventory service use?",
         "What is the inventory service database password?"),
        ("Deployments for Cedar run from the release branch.",
         "Which branch is used to deploy Cedar?",
         "What command rolls back a Cedar deployment?"),
        ("For the dashboard, we chose a dark blue theme.",
         "Which color scheme did we pick for the dashboard?",
         "Who designed the dashboard theme?"),
    ],
    "holdout": [
        ("The search worker processes up to sixteen jobs per batch.",
         "How many tasks does the search worker handle at once?",
         "How many search worker retries are allowed?"),
        ("The Nimbus cache expires entries after thirty minutes.",
         "What is the Nimbus cache time to live?",
         "What is the maximum size of the Nimbus cache?"),
        ("We will use WebSocket for the notification stream.",
         "Which protocol carries notifications?",
         "Which port hosts the notification stream?"),
        ("The report generator writes output in CSV format.",
         "What file type does the report generator produce?",
         "Where does the report generator save its output?"),
        ("Integration tests for the payment adapter run on Fridays.",
         "On which day do payment adapter integration tests run?",
         "Who maintains the payment adapter integration tests?"),
    ],
}


def evaluate(root, conversation_id, cases, embedder):
    directory = Path(root) / conversation_id
    directory.mkdir(mode=0o700)
    conversation = Conversation(root, conversation_id, create=True)
    try:
        conversation.data["messages"] = [
            {"role": "user", "content": source} for source, _, _ in cases]
        conversation.save()
    finally:
        conversation.close()
    history_vectors._rebuild(root, conversation_id, embedder)
    observations = []
    for position, (_, answerable, missing) in enumerate(cases):
        for label, query in (("answerable", answerable), ("missing", missing)):
            result = history_vectors._search(root, conversation_id, query, 4, embedder)
            observations.append({
                "label": label,
                "query": query,
                "top_score": result["results"][0]["score"],
                "source_score": next((item["score"] for item in result["results"]
                                      if item["message_index"] == position), None),
                "source_rank": next((rank for rank, item in enumerate(result["results"], 1)
                                     if item["message_index"] == position), None),
            })
    return observations


def summarize(observations, threshold):
    positives = [item for item in observations if item["label"] == "answerable"]
    negatives = [item for item in observations if item["label"] == "missing"]
    return {
        "answerable_with_source_in_filtered_top_four": sum(
            item["source_score"] is not None and item["source_score"] >= threshold
            for item in positives),
        "answerable_total": len(positives),
        "missing_with_any_filtered_result": sum(
            item["top_score"] >= threshold for item in negatives),
        "missing_total": len(negatives),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="moirai-relevance-") as root:
        os.chmod(root, 0o700)
        embedder = history_vectors.LocalEmbedder(args.model_dir)
        try:
            calibration = evaluate(root, "1111111111111111", CASES["calibration"], embedder)
            holdout = evaluate(root, "2222222222222222", CASES["holdout"], embedder)
        finally:
            embedder.close()
    threshold = math.nextafter(max(item["top_score"] for item in calibration
                                   if item["label"] == "missing"), math.inf)
    print(json.dumps({
        "scope": "synthetic topic-disjoint calibration and holdout; not a production threshold",
        "threshold": threshold,
        "calibration": {"unfiltered": summarize(calibration, -math.inf),
                        "filtered": summarize(calibration, threshold), "cases": calibration},
        "holdout": {"unfiltered": summarize(holdout, -math.inf),
                    "filtered": summarize(holdout, threshold), "cases": holdout},
    }, indent=2))


if __name__ == "__main__":
    main()
