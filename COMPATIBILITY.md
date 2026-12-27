# Gateway and client compatibility matrix

| Client or path | Chat | Streaming | Client-owned tools | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| OpenAI-compatible request shape through the proxy | Yes | Yes | Yes: Qwen3.5/3.8, Granite-H, RWKV-7 | `test_proxy.py`, `test_gateway.py`, `test_parity.py` | Supported |
| Chatbox/Qwen | Yes | Yes | Not established | Live Qwen 2.5 32B smoke test; setup in `../CHATBOX.md` | Chat only |
| Continue CLI 1.5.47 / Granite-H Q4 | Yes | Yes | Read-only `Read` round trip | Live 2026-11-25 validation plus gateway regression | Supported, read-only |
| Continue CLI 1.5.47 / Qwen3.8-27B Q4_K_M | Yes | Yes | Read-only `Read` round trip through the C gateway/proxy | Live 2026-12-04 validation: exact random file token returned | Supported for this read-only path; strict JSON output remains model-dependent |
| RWKV-7 1.5B / Continue Chat | Yes, native smoke | Yes | Read-only round-trip path | Installed-layout coordinator chat, state handoff, strict tool tests | One real model-emitted `Read` round trip through the gateway (FP16 and Q8_0); Continue CLI `Read` round trip passed 6 of 6 on FP16 (`tests/e2e_continue.py`); Q8_0, multi-step use and the Continue IDE extension not tested |
| Every Moirae model: Qwen 2.5 32B/72B, DeepSeek-R1 Qwen/Llama, DeepSeek-V2-Lite, Kanana-2, Granite 4.0 H and 4.2, Mamba-Codestral, Zamba2, Jamba, BitNet, Falcon3 | Yes (system prompt and history rendered per official template) | Yes | No (chat only) | Template oracle against installed models, Python/C frame parity for all 18 catalog templates, discovery tests | Supported for chat; live-checked on Granite 4.2 8B and Mamba-Codestral |
| Qwen3.8-27B / `moirai-chat --workspace` | Yes | Yes | Yes (read, search, edit, command, memory status) | Live coding sessions (`tests/live_coding_session.py`), `test_qwen_tools.py`, `test_chat_client.py` | Supported |
| Continue write/terminal actions | Not claimed | Not claimed | Not tested | None | Unsupported |
| Cline/Roo | Not claimed | Not claimed | Not tested | None | Unsupported |
| C99 gateway | Yes | Yes | Granite-H, RWKV-7 and Qwen3.5/3.8 call/return round trips | Binary suite and Python/C parity fixtures | Core + client-owned and configured read-only MCP supported; write policy unsupported |

The release gate below covers the repeatable local portions of this matrix.
Live model/client evidence is retained in the roadmap and README; it must be
repeated when the client, model template, or tool protocol changes.

The C gateway now provides the Phase 8–11 core controls: 32 MiB native-frame
limit (room for pictures), bounded queued admission, overload responses,
readiness, aggregate metrics, configuration checks, and executable validation.
The separate proxy owns the network body's 32 MiB limit, authenticated access,
CORS, and origin gating.
ChatML and Granite-H first-turn frames and exact transcript-extension reuse
now have Python/C byte parity.
Configured MCP orchestration in C owns discovery selection, model-loop policy,
strict parsing, one-time calls, and round bounds, over its own stdio client. It
intentionally does not claim write-capable agent policy. Pressure-gated same-engine
suspend/resume, bounded history search and conversation compaction (ChatML, ChatML without a
default system turn, and Granite-H templates) are covered.
The C gateway no longer launches Python at all. MCP discovery and calls use a
native stdio client with JSON Schema argument validation, history search uses a
native MiniLM client, WordPiece tokenizer, and SQLite vector index, and model
discovery is built in. Tool results reach the model in the same canonical form
as from the Python gateway (`content`, `structuredContent`, `isError`).
Basic managed create/resume/release/title, clean exact engine-link resume, and
Python-compatible conversation replay are now covered. Fork and crash-recovery
maintenance parity remain unclaimed.
Ownership digest/link write and match run natively in C. The former
`moirai.lifecycle_helper` worker has been removed; C never called its
compaction planner.
See Roadmap Phases 13 and 14 for the feature-gated parity and measurement plan.
