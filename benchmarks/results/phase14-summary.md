# Phase 14 synthetic Python/C measurement (historical HTTP-gateway run)

This report is retained as the measurement made before the gateways' HTTP
endpoints were removed; it is not a measurement of today's required proxy
front end. Representative synthetic run: Apple M5 Max, 128 GiB, macOS 27.0.1, Python
3.12.6, C99 built with the current macOS SDK. Each workload used 3 warm-up
and 10 measured runs against the same fake Moirae fixture.

| Workload | Python median | C median | Decision | Python RSS | C RSS |
| --- | ---: | ---: | --- | ---: | ---: |
| health | 0.473 ms | 0.387 ms | C faster | 24.2 MiB | 1.9 MiB |
| readiness | 0.489 ms | 0.374 ms | C faster | 25.0 MiB | 2.0 MiB |
| chat | 331.0 ms | 447.7 ms | Python faster | 25.2 MiB | 2.0 MiB |
| reuse | 347.0 ms | 460.8 ms | Python faster | 25.3 MiB | 2.0 MiB |
| streaming | 348.3 ms | 453.3 ms | Python faster | 24.8 MiB | 2.0 MiB |
| 64 KiB text | 351.2 ms | 459.3 ms | Python faster | 27.2 MiB | 2.9 MiB |
| client tool call | 290.4 ms | 395.9 ms | Python faster | 25.2 MiB | 2.0 MiB |
| MCP loop | 933.7 ms | 1377.8 ms | Python faster | 69.5 MiB | 2.1 MiB |
| history helper | 178.9 ms | 244.5 ms | Python faster | 25.3 MiB | 2.1 MiB |
| disconnect drain | 383.9 ms | 490.7 ms | Python faster | 24.5 MiB | 2.0 MiB |

## Interpretation

- C has a consistent gateway-RSS advantage on the sampled machine.
- C is faster for lightweight liveness/readiness HTTP paths.
- Python is faster for complete fake-engine workflows in this synthetic run.
  These workloads include process startup and fixed fake-model delays; the
  results are not model-token throughput measurements.
- The MCP sample includes helper transport/process cost. C still delegates
  stdio lifecycle to the Python helper, so parity and lower RSS are the
  stronger outcomes than endpoint latency.

## Decisions

Use C where low resident memory and lightweight gateway endpoints matter.
Keep Python as the preferred workflow/orchestration reference until a
representative real-model run demonstrates an end-to-end benefit; the
synthetic run does not justify replacing it for tool/history/MCP workloads.

Raw records and analyzer output are in `phase14-synthetic.jsonl` and
`phase14-synthetic-report.json`.
