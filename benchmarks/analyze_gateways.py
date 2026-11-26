#!/usr/bin/env python3
"""Summarize benchmark_gateways.py JSONL with deterministic percentiles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def percentile(values, percent):
    ordered = sorted(values)
    if not ordered:
        return None
    index = max(0, min(len(ordered) - 1,
                       round((percent / 100) * (len(ordered) - 1))))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--noise-percent", type=float, default=10.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines()
            if line.strip()]
    grouped = {}
    for row in rows:
        grouped.setdefault((row["implementation"], row["workload"]), []).append(row)
    summaries = {}
    for (implementation, workload), samples in grouped.items():
        latencies = [sample["latency_ns"] for sample in samples]
        rss = [sample["rss_kib"] for sample in samples
               if sample["rss_kib"] is not None]
        first = [sample["first_event_ns"] for sample in samples
                 if sample.get("first_event_ns") is not None]
        summaries[(implementation, workload)] = {
            "runs": len(samples),
            "latency_ns": {
                "median": percentile(latencies, 50),
                "p95": percentile(latencies, 95),
                "p99": percentile(latencies, 99),
                "mean": round(statistics.mean(latencies)),
                "stdev": round(statistics.pstdev(latencies))
                if len(latencies) > 1 else 0,
            },
            "first_event_ns": {
                "median": percentile(first, 50),
                "p95": percentile(first, 95),
            },
            "rss_kib_median": percentile(rss, 50),
            "threads_max": max(
                (sample["threads"] for sample in samples
                 if sample["threads"] is not None), default=None),
        }
    comparisons = []
    for workload in sorted({key[1] for key in summaries}):
        python = summaries[("python", workload)]
        c = summaries[("c", workload)]
        python_median = python["latency_ns"]["median"]
        c_median = c["latency_ns"]["median"]
        change = ((c_median / python_median - 1) * 100
                  if python_median else 0.0)
        comparisons.append({
            "workload": workload,
            "python": python,
            "c": c,
            "median_latency_change_percent": round(change, 2),
            "decision": "no material difference"
            if abs(change) <= args.noise_percent
            else "C faster" if change < 0 else "Python faster",
        })
    print(json.dumps({
        "noise_percent": args.noise_percent,
        "comparisons": comparisons,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
