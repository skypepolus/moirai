"""Evaluate an offline extractive QA model as a model-independent evidence gate."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moirai.history_evidence import ExtractiveEvidence


CASES = [
    ("What was the database migration codename?",
     "The database migration codename is Juniper Lantern.", "Juniper Lantern"),
    ("What protocol did we choose for notifications?",
     "The notification stream uses WebSocket.", "WebSocket"),
    ("How long is the Atlas API retry delay?",
     "For the Atlas API, retry failed requests after two seconds.", "two seconds"),
    ("Which database stores the inventory records?",
     "The inventory service stores its records in PostgreSQL.", "PostgreSQL"),
    ("Which branch deploys Cedar?",
     "Deployments for Cedar run from the release branch.", "release branch"),
    ("How many jobs does the search worker process at once?",
     "The search worker processes up to sixteen jobs per batch.", "sixteen jobs"),
    ("When does the Nimbus cache expire entries?",
     "The Nimbus cache expires entries after thirty minutes.", "thirty minutes"),
    ("What format does the report generator write?",
     "The report generator writes output in CSV format.", "CSV"),
    ("On which day do payment integration tests run?",
     "Integration tests for the payment adapter run on Fridays.", "Fridays"),
    ("Which color was chosen for the dashboard?",
     "For the dashboard, we chose a dark blue theme.", "dark blue"),
    ("When is the database migration deadline?",
     "The database migration codename is Juniper Lantern.", None),
    ("Who maintains the payment adapter integration tests?",
     "Integration tests for the payment adapter run on Fridays.", None),
    ("What was the secret comet called?",
     "The database migration codename is Juniper Lantern.", None),
    ("What is the Atlas API authentication method?",
     "For the Atlas API, retry failed requests after two seconds.", None),
    ("How many search worker retries are allowed?",
     "The search worker processes up to sixteen jobs per batch.", None),
    ("What command rolls back a Cedar deployment?",
     "Deployments for Cedar run from the release branch.", None),
    ("What is the maximum Nimbus cache size?",
     "The Nimbus cache expires entries after thirty minutes.", None),
    ("Who designed the dashboard theme?",
     "For the dashboard, we chose a dark blue theme.", None),
    ("Where is the generated report saved?",
     "The report generator writes output in CSV format.", None),
    ("What caused the last Atlas API outage?",
     "For the Atlas API, retry failed requests after two seconds.", None),
    ("What is the payment integration test command?",
     "Integration tests for the payment adapter run on Fridays.", None),
    ("Who approves Cedar deployments?",
     "Deployments for Cedar run from the release branch.", None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, required=True)
    parser.add_argument("--native-weights", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    with ExtractiveEvidence(str(args.model_dir), str(args.native_bin),
                            str(args.native_weights), null_margin=0) as verifier:
        for question, context, expected in CASES:
            prediction = verifier.verify(
                question, {"results": [{"message_index": 0, "excerpt": context}]})
            supported = prediction["status"] == "supported"
            passed = (expected is not None and supported
                      and (prediction["answer"] in expected or expected in prediction["answer"])
                      if expected is not None else not supported)
            cases.append({"question": question, "context": context, "expected": expected,
                          "prediction": prediction, "passed": passed})
    positives = [case["prediction"].get("margin") for case in cases
                 if case["expected"] is not None]
    negatives = [case["prediction"].get("margin") for case in cases
                 if case["expected"] is None and case["prediction"].get("margin") is not None]
    thresholds = {}
    for threshold in (0, 0.5, 1.0, 1.5, 2.0):
        passed = 0
        for case in cases:
            margin = case["prediction"].get("margin")
            supported = margin is not None and margin >= threshold
            expected = case["expected"]
            if ((expected is None and not supported)
                    or (expected is not None and supported
                        and (case["prediction"].get("answer") in expected
                             or expected in case["prediction"].get("answer")))):
                passed += 1
        thresholds[str(threshold)] = {"passed": passed, "total": len(cases)}
    print(json.dumps({
        "passed": sum(case["passed"] for case in cases),
        "total": len(cases),
        "positive_margins": positives,
        "negative_supported_margins": negatives,
        "thresholds": thresholds,
        "cases": cases,
    }, indent=2))
    return 0 if all(case["passed"] for case in cases) else 1


if __name__ == "__main__":
    sys.exit(main())
