# Python gateway compatibility matrix

| Client or path | Chat | Streaming | Client-owned tools | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| OpenAI-compatible request shape | Yes | Yes | Yes, Granite-H | `test_gateway.py` | Supported |
| Chatbox/Qwen | Yes | Yes | N/A | Live Qwen 2.5 32B smoke test | Chat only |
| Continue CLI 1.5.47 / Granite-H Q4 | Yes | Yes | Read-only `Read` round trip | Live 2026-11-25 validation plus gateway regression | Supported, read-only |
| RWKV-7 1.5B / Continue Chat | Yes, native smoke | Yes | Read-only round-trip path | Installed-layout coordinator chat, state handoff, strict tool tests | Supported infrastructure; live model-emitted calls pending |
| Continue write/terminal actions | Not claimed | Not claimed | Not tested | None | Unsupported |
| Cline/Roo | Not claimed | Not claimed | Not tested | None | Unsupported |
| C99 gateway | Yes | Yes | Granite-H call/return round trip | Binary suite and Python/C parity fixtures | Core + client-owned and configured read-only MCP supported; write policy unsupported |

The release gate below covers the repeatable local portions of this matrix.
Live model/client evidence is retained in the roadmap and README; it must be
repeated when the client, model template, or tool protocol changes.

The C gateway now provides the Phase 8–11 core controls: 1 MiB request limit,
bounded queued admission, overload responses, readiness, aggregate metrics,
configuration checks, executable validation, and authenticated/CORS gating.
Its restricted C release scope accepts exactly one configured origin.
ChatML and Granite-H first-turn frames and exact transcript-extension reuse
now have Python/C byte parity.
Configured MCP orchestration uses the existing Python stdio helper as the
trusted transport while C owns discovery selection, model-loop policy, strict
parsing, one-time calls, and round bounds. It intentionally does not claim
managed compaction replacement or write-capable agent policy. Pressure-gated
same-engine suspend/resume and bounded helper-backed history search are covered;
compaction remains planning-only until C has safe engine-link replacement.
Ordinary C chat, tools, pressure policy, and release/metrics paths do not
launch Python. A Python lifecycle worker remains only for canonical ownership
digest compatibility and history operations; configured MCP also continues to
use the tested Python MCP transport helper.
Basic managed create/resume/release/title and clean Python-compatible
conversation replay are now covered; exact engine-link, fork, and crash
recovery parity remain unclaimed.
Ownership digest/link write and match now run natively in C. The lifecycle
helper is limited to history/ML operations and optional tokenizer planning.
See Roadmap Phases 13 and 14 for the feature-gated parity and measurement plan.
