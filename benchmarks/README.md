# Gateway benchmark procedure

Build the C gateway, then collect equivalent fake-Moirae samples:

```bash
make build/moirai CC='xcrun --sdk macosx clang'
python3 benchmarks/benchmark_gateways.py \
  --workloads health,readiness,chat,reuse,stream,large,tool,mcp,history,disconnect \
  --warmup 3 --runs 10 --output benchmarks/results/synthetic.jsonl
python3 benchmarks/analyze_gateways.py \
  --noise-percent 10 benchmarks/results/synthetic.jsonl \
  > benchmarks/results/synthetic-report.json
```

Each row records implementation, workload, iteration, commit, platform and
hardware, total and first-event nanoseconds, gateway RSS, and thread count.
Raw output is kept machine-readable. The analyzer uses deterministic rounded
nearest-rank percentiles and labels differences within the configured noise
threshold as “no material difference.”

These synthetic results isolate gateway/parity overhead but intentionally use
the fake engine's fixed delays and do not represent model throughput. For
real-model measurements, use the same gateway/request sequence with the
selected Moirae model, record its own timing output separately, and keep model
startup and steady-state trials distinct.
