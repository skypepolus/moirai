# Current phase: live verification and quality (Phases 15-16), and what followed

## Status

Phase 15 is complete: the C gateway runs with no Python process. It has its own
MCP stdio client with schema validation, native history search (MiniLM, a
WordPiece tokenizer and a SQLite vector index), native model discovery, and C
MCP servers for the reflection scratchpad, timers and alarms, and a clock
(`build/moirai-reflection`, `build/moirai-timers`, `build/moirai-clock`).

Phase 16 is in progress. Continuous integration is defined as Makefile targets (the GitHub workflows that ran them were
removed for now; commit `f5a5398` has them): a fast tier, a sanitizer tier and a live-model tier, with ASan/UBSan and
ThreadSanitizer clean on the gateway. The C paths had only been tested against fake engines,
so they were run against real models. With Granite 4.0 H Small Q4_K_M through
`build/moirai`, `tests/e2e_granite.py` passed 28 of 28 history-search and
reflection cases after one fix. With RWKV-7 1.5B through the Python gateway, the
Continue CLI `Read` round trip passed 6 of 6 (`tests/e2e_continue.py`); the model
answers simple arithmetic wrongly, which is a model limit. The live runs found a
real bug: "new" managed session IDs repeated and silently adopted an older
conversation's transcript (fixed, with a regression test). Three gateway
lock-up defects were then fixed with tests: a failed first turn orphaned its
session, shutdown waited on session start-up, and a wrong `session_root` hung
silently. Open defects and the quality plan are in [ROADMAP.md](ROADMAP.md)
Phase 16.

Since Phase 16, both gateways (`src/*.c` and `moirai/*.py`, kept equal by `tests/test_parity.py` and the other `*_parity.py`
tests) serve Qwen3.5/3.8 as a managed coding model: client-owned tools (`src/qwen_tools.c`), thinking and effort options,
pictures and videos, approvals that the dashboard answers (`src/approvals.c`, `moirai/approvals.py`), timers and wake-ups,
conversation compaction on by default with a summary the live session writes itself and progress events, and an idle
suspend whose resume reads the engine's KV checkpoint (moirae) instead of the whole history. `moirai-chat` is the client for
all of it. The ananke dashboard starts and watches the gateway, shows the tool calls and approvals, and keeps a disk quota.
Both gateways serve only the native protocol on a Unix socket (`moirai/native.py`, `src/native.c`;
[NATIVE_PROTOCOL.md](NATIVE_PROTOCOL.md)), held to the same recorded exchanges (`tests/native/`); an OpenAI proxy
(`src/proxy.c`, installed; `moirai/proxy.py`, reference) runs on top of either.

Moirai currently provides Python and C99 native gateways plus one
OpenAI-compatible HTTP proxy in front of either gateway. Chatbox has been exercised against a real
Qwen2.5-32B Q4_K_M model. Gateway tests use a fake Moirae session. The Python
MCP CLI and managed gateway can discover and orchestrate configured local stdio
tools with namespaced, allowlisted calls. Client-owned coding-agent tools are
also supported for Qwen3.5/3.8, Granite-H and RWKV-7: Moirai returns OpenAI `tool_calls`, accepts the
subsequent tool result, and never executes the client-owned action. The Python
gateway supports catalog-backed chat templates and a role-labeled transcript
fallback. Continue CLI 1.5.47 completed a live read-only Granite-H
workspace-tool round trip, and Aider completed an earlier two-turn live edit
smoke test. The C99 gateway serves the Phase 13 feature set (Granite-H client tools,
configured MCP, history search) without Python.

The Python implementation also provides a standalone local terminal chat with
explicit code-file attachments and same-ID Moirae session restart. Its current
coverage includes a live Qwen terminal-to-gateway handoff.
It is a chat interface, not an autonomous coding agent, and does not coordinate
model-resource limits with the native gateway or OpenAI proxy.

The Python gateway and terminal use OS locks and clean-state metadata for
exclusive ownership and incremental handoff. A private canonical JSON
conversation links model-specific engine sessions; eligible ChatML histories
can be replayed to a new model. Incomplete turns and unclean engine sessions
are rejected on normal resume. Python maintenance commands can inspect and
fork completed history after a crash, explicitly stop a linked engine, and
guardedly collect unreferenced engine directories. These commands require
operator checks for non-cooperating users and have isolated fake-engine tests,
not live crash tests. A live Qwen 32B/72B/32B replay was exercised. The C99
gateway takes the same conversation and owner locks and writes the same `conversation.json`, and collects engine
sessions with `--gc-sessions`; the inspect, fork and stop commands are Python only.

Phase 8 hardened the Python implementation without moving agent or MCP logic
into Moirae. It adds explicit evidence for malformed model output, disconnect
and cancellation behavior, concurrent access, prompt-injection framing,
redaction, aggregate performance measurements, and session recovery. The
hardening checkpoint is complete; the next phase adds configuration readiness,
followed by stricter queue and cancellation policy. C99 support was
deferred until the Python feature set was complete (it followed in Phases 12 and 13, below).

Phase 9 validates gateway configuration without launching Moirae, MCP servers,
or the native socket. Gateway liveness is separate from selected-model
readiness: native `hello` and `ready` report it, and the proxy exposes the
corresponding `/health` and `/ready` HTTP endpoints.

Phase 10 bounds concurrent generation admission with a FIFO queue. Waiting
requests have finite capacity and deadlines and can be abandoned on shutdown or
client disconnect. Active generations drain after disconnect because the
current Moirae protocol does not provide cancellation.

Phase 11 documents the supported compatibility matrix and prevents unsafe
non-loopback exposure at the proxy. The release gate covers configuration,
proxy authentication/CORS, Continue client-owned tools, disconnect draining,
and configured MCP orchestration without claiming write-agent or Cline/Roo
parity.

Phase 12 ports the gateway's bounded-request, readiness, preflight, metrics,
and security core to C99. Python remains the behavioral reference for managed
conversation ownership, memory, MCP orchestration, and client-owned tool loops.

The follow-on roadmap begins with byte-for-byte Python/C prompt and transcript
fixtures, then ports catalog rendering, managed ownership, client tool calls,
configured MCP, and optional memory/compaction state machines in that order.
Each milestone has its own parity exit before advertised support expands.
Phase 14 then benchmarks equivalent Python/C workloads and decides per feature
whether C materially improves latency, RSS, throughput, or reliability.

Phase 14's first synthetic matrix is a historical measurement from before the
gateway HTTP endpoints were removed. It measured lightweight HTTP paths and
gateway text/stream/reuse/tool/MCP/history/disconnect workflows, process
RSS and threads, and deterministic p50/p95/p99 latency. Results support a
workload-specific split: C for low-RSS readiness/liveness paths and Python for
the currently faster complete orchestration workflows.

Historically, Phase 13.1 began by closing the deterministic supported-core
fixtures, with catalog prompt-frame equality and exact-transcript reuse as the
next milestone. Unsupported multi-role/tool state remained explicitly outside
the C matrix at that checkpoint.

Phase 13's supported C scope is complete: prompt/reuse, managed replay and
clean exact-link handoff, client-owned tools, configured MCP, and bounded
pressure/history lifecycle are covered, and so is conversation compaction (a native port of
the Python behavior, tested against it; the summaries roll forward in both gateways). Both gateways
report `moirai.capabilities`, answer a prompt that does not fit with 400 `context_length_exceeded`,
and refuse tools for a model without client-tool support; RWKV-7 client tools and MCP orchestration
are in both. Fork/crash maintenance tooling remains an
unadvertised deferred gate. The next
phase is benchmark measurement over these equivalent supported surfaces.

## Architectural boundary

- **Moirai owns:** chat API compatibility, conversation adaptation, MCP
  client connections, tool selection and validation, tool execution, and the
  bounded agent loop, including the native terminal interface.
- **Moirae owns:** model inference and its existing text-based session
  protocol. The initial implementation should not require Moirae or Ananke
  changes.
- **The coding assistant owns its workspace actions:** file edits and
  terminal operations supplied by an IDE should remain client-executed tools.
  Moirai should return those calls in the OpenAI-compatible tool-call format
  and accept the corresponding tool results.
- **Moirai owns configured MCP actions:** tools discovered from configured
  MCP servers can be executed inside moirai. Keep these distinct from tools
  that the coding client must run.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the existing request and session
flow.

## Completed foundation

1. Continue CLI uses the installed C OpenAI proxy (`moirai-proxy`) with
   role-aware context in front of either gateway; the Python proxy remains the
   parity/development reference.
2. Local stdio MCP discovery, allowlists, schema checks, lifecycle cleanup, and
   explicit CLI confirmation are implemented.
3. Managed Granite-H sessions can run bounded configured-MCP loops.
4. Client-visible and internal tool events remain separate.
5. Client-owned and MCP tool paths have fake-model and real-protocol coverage.

## Safety and reliability requirements

- Only configured servers and tools may run. Treat model output and tool
  results as untrusted data.
- Validate tool names, argument schemas, payload sizes, timeouts, and maximum
  tool rounds. Never execute malformed or unknown calls.
- Start with read-only tools. Require explicit user approval before enabling
  side-effecting tools.
- Serialize model generation consistently with the existing one-live-session
  coordinator. Define and test cancellation and disconnect behavior.
- Hold the per-session ownership lock through engine shutdown and history
  updates; reject simultaneous ownership. On crash, verify child processes and
  reconcile incomplete history before allowing a handoff. Resource limits for
  different sessions remain a separate decision.
- Keep streaming correct: do not leak a provisional tool-request envelope as
  assistant text. Initially, streaming may begin only after tool orchestration
  has reached the final answer.

## Phase 8 exit criteria

- Malformed model tool calls and oversized or untrusted results fail
  explicitly without exposing sensitive payloads.
- Client disconnects and cancellation boundaries leave the engine session in
  a known, tested state.
- Concurrent request rejection and process/resource diagnostics remain
  deterministic.
- Prompt injection through tool results remains data, not protocol controls.
- The Continue, Chatbox, and existing Python/C gateway paths remain covered.
- C99 MCP/tool parity is deferred until the planned Python features are
  complete; it must not be implied by Python-only support.

## Out of scope for this phase

- Adding MCP or agent orchestration to Moirae.
- Remote MCP transports before local stdio is proven.
- Unrestricted shell, filesystem, network, or other write-capable tools.
- Claiming full Continue/Cline/Roo agent compatibility before tool-call
  request/response behavior is tested with those clients.

## Next steps (Phase 16)

1. Done: `--gc-sessions` was run on `~/.moirae/session`: 400 collectable sessions
   (1.9 GB) removed, the 12 referenced kept. Both gateways now remove the engine
   sessions they create and nobody can resume (ROADMAP Phase 16.2).
2. Runaway replies past end tokens: fixed. The gateways sent every non-ChatML
   template's special tokens as plain text; they are control tokens now.
   Long contexts: transformers keep memory compaction; the recurrent models
   rewind their history instead. Done for RWKV-7 and Mamba-Codestral (the saved
   state covers the history, so the next prompt starts it over). Granite-H,
   Zamba2 and Jamba keep an attention cache as large as the context window, so
   they get gateway compaction (both gateways) and a restart checkpoint
   instead. See [moirae/PHASE.md](../moirae/PHASE.md).
3. Deferred until another developer joins: bring the GitHub workflows back (`ci.yml`, and `live.yml` on a runner with
   the weights; both are in commit `f5a5398`), run them once and fix whatever the hosted environment shows.
4. Fuzz targets exist (`make fuzz`, `tests/fuzz/`); the next step is coverage-guided
   runs with libFuzzer where available, and fuzzing the engine frontends' parsers.
5. Extend the live evaluations: Q8_0, multi-step tool use, more models, and the
   Continue IDE extension.
6. Reduce maintenance cost and start-up time. Status: the chat templates have one source (`ananke/chat_templates.json`,
   with the C header `ananke/include/moirae_chat_templates.h`); the registries and everything else are still written twice
   and kept equal by parity tests; `src/main.c` is not split (about 2,900 lines, `src/coord.c` about 2,950); the history hash cache is in
   memory only (`src/history.c`), so it is lost at every start; whether MiniLM is kept warm has not been checked. See the
   root `TODO.md`, "Every feature is written twice".
7. Open work of the whole project is in the root [TODO.md](../TODO.md); this file keeps the phase history.
