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

## Experimental alternate allocator

On macOS, set `MOIRAI_C_ALLOCATOR=/absolute/path/to/libproteus-mt3.dylib`
before invoking the runner to interpose the allocator only into the C gateway.
Moirai strips `DYLD_INSERT_LIBRARIES` and `LD_PRELOAD` from all engine, MCP,
and lifecycle helper children.

Proteus `a69eece` required one portability-only inspection patch to build on
Apple arm64: removing an unused x86-only `<immintrin.h>` include. It is not a
product dependency. A 10-run matched trial found no material C latency change
(all medians remained within 6%) and roughly unchanged 2 MiB gateway RSS, so
Moirai does not adopt Proteus unconditionally.
