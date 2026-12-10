# Moirai roadmap

This roadmap builds from the original local OpenAI-compatible gateway and standalone
terminal chat toward coding-assistant use and moirai-owned MCP orchestration.
The architecture boundary is deliberate: Moirae stays a text-generation engine; moirai owns
conversation adaptation, process/resource supervision, and tool policy and
execution.

Features were implemented and validated in Python first, and the C99 gateway
followed (Phases 12-15); the Python gateway stays the behavioral reference.
Claim C support for a feature only where a Python/C parity test covers it
(Phase 13, and the parity list in Phase 17); some features remain Python-only.

## 0. Local chat gateway — complete (historical HTTP milestone)

- Python and C99 gateway implementations; those OpenAI routes are now owned by
  the separate proxy.
- `/v1/models`, `/health`, and streaming/non-streaming
  `/v1/chat/completions`.
- Moirae session startup, wire framing, reply parsing, session reuse, and
  shutdown.
- Fake-session tests for both gateway implementations.
- Chatbox smoke test with a real Qwen2.5-32B Q4_K_M model.

## Native terminal chat — initial implementation

- The Python terminal UI starts its own Moirae session, streams chat, and
  attaches explicitly selected text files to a user message.
- A stopped conversation can be restarted by its printed ID. The UI can switch
  models and set a title; it does not display old messages or execute workspace
  actions.
- Fake-engine tests cover same-ID restart and shutdown. A live Qwen
  terminal-to-gateway handoff was exercised. The Python UI and gateway
  coordinate session ownership but do not enforce model resource limits.
- Future work for this terminal: visible conversation history and any
  workspace actions with explicit approval; no autonomous tool calls. The
  separate socket client `moirai-chat` (`moirai/chat.py`, Phase 17) does show
  the history on resume and runs workspace tools with approval.

## Per-session ownership and history — Python implementation

**Goal:** allow the gateway and standalone UI to coexist while each session is
owned by only one of them at a time.

- Python stores a private JSON conversation, optional title, pending turn, and
  model-specific engine links under `~/.moirai/session/<16-hex-conversation-id>/`.
  Engine records retain identity, configuration hash, clean status, and turn
  count. Moirae's token history remains under `~/.moirae/session/`.
- The Python gateway and terminal hold OS-backed conversation and engine locks
  through shutdown. Matching links resume only with the original configuration;
  supported ChatML conversations can instead be replayed to a new target session.
  Model-specific output controls and incomplete legacy transcripts prevent
  replay; unclean sessions prevent automatic resume. A crash releases the
  lock but does not prove child processes or history are safe. Cooperating
  processes must use the same ownership root.
- An opt-in gateway API accepts a session ID and one new user turn, avoiding
  replay of the full transcript. It can report and release its active session.
- Python maintenance commands inspect crashes, explicitly stop linked engines,
  fork completed replayable history without altering the pending source turn,
  and list or explicitly delete unreferenced engine directories. Deletion
  requires operator-confirmed quiescence and cannot prove that omitted roots
  or non-cooperating processes are inactive.
- Fake-engine tests cover contention, handoff, model switches, stale links,
  recovery, and guarded collection. Live Qwen handoff and 32B/72B replay were
  exercised; recovery and collection have not been tested with live crashes.
  A model switch is preflighted against the target's context only when the
  target has `compaction` or `transfer` configured (Phase 3); XML import/export
  and visible history in the terminal UI remain future work. Stored prompts and
  code use restrictive local permissions but are not encrypted.
- Different sessions may have different owners. Decide model concurrency and
  resource limits separately; direct Moirae processes do not honor the
  ownership locks. The C99 gateway takes the same `conversation.lock` and
  `owner.lock` files under the same ownership root (Phase 13.3), but the
  maintenance commands (inspect, stop, fork, `gc list/delete`) are Python-only;
  C has `--gc-sessions`.

**Exit condition:** tests cover competing gateway/UI ownership, clean handoff,
crash recovery, incomplete readable history, and independent sessions, without
changing existing gateway behavior or implying unimplemented concurrency guarantees.

## 1. Coding-assistant chat compatibility — in progress

**Goal:** make the existing text-completion path useful in an editor before
adding autonomous actions.

- Use Continue Chat mode as the first coding-assistant compatibility target.
- Exercise model listing, completion, SSE streaming, pasted/attached code
  context, and larger editor-generated prompts.
- Inspect real client request shapes. Preserve relevant system, developer,
  user, and assistant context in a moirai-side adapter rather than silently
  discarding it.
- The Python gateway now accepts text-only system, developer, user, and
  assistant messages. On a new or rebuilt session it uses the configured
  catalog template or a role-labeled transcript fallback; on an exact
  transcript extension it reuses the live session and sends only the new
  user turn. Some templates do not preserve all roles.
- The fallback is not native role-aware prompting. The C99 gateway has since
  been brought to the same catalog rendering and exact-extension reuse
  (Phase 13.2; byte parity in `tests/test_parity.py`). Aider passed a
  two-turn live edit smoke test but rebuilt
  the model session between turns; actual Continue Chat behavior remains
  unverified.
- Keep the Moirae-facing transport text-only: adapt the conversation in
  moirai and define how the active session is matched to the client-visible
  transcript.
- Document unsupported behaviors and configure the client to avoid
  autocomplete or agent features that require APIs moirai does not yet
  implement.

**Exit condition:** Continue Chat mode can use moirai for code questions with
repeatable context and streaming behavior; existing Chatbox requests still
work.

## 2. Explicit model selection and switching

**Goal:** make model selection predictable for clients and users.

- Keep the proxy's `/v1/models` as the source of configured model IDs exposed to OpenAI clients and verify model
  selection using those exact IDs.
- Replace silent fallback to the default model for an unknown requested model
  with a clear client error. Keep the default only when the request omits a
  model.
- On a valid switch, close the current live session before starting the
  selected model. Return an explicit error if session creation or startup
  fails.
- Keep one live model session in the initial design. Switching back to a
  previous model reloads it; do not retain multiple warm sessions until
  resource measurements justify that trade-off.

**Status:** implemented in both gateways and translated by the proxy. An unknown model is HTTP 404
(`unknown model: ID`), a non-string model is 400, and an omitted model uses the
configured default; a switch closes the live session before the next one starts
(`tests/test_gateway.py`: `test_unknown_model_is_rejected`,
`test_non_string_model_is_rejected`, `test_omitted_model_uses_default`,
`test_model_switch_replaces_session`, whose process assertions are Python-only).
Switching inside Chatbox or a coding client has not been recorded separately.
Moving a managed conversation to another model is described in Phase 3.

**Exit condition:** switching between configured models works in Chatbox and
the selected coding-assistant client; unknown IDs and failed startups are
reported rather than silently selecting a different model.

## 3. Conversation memory, search, and compaction

For this roadmap, **memory compaction** means reducing the active
conversation's context, not deleting canonical history or automatically
creating persistent cross-chat user memory.

**Goal:** keep long coding and tool-using conversations within the model's
context budget while preserving and retrieving earlier conversation history.

**Status:** the Python history CLI can explicitly rebuild and search private
per-conversation SQLite full-text and local embedding indexes of completed
canonical messages. Both return message references and reject stale indexes.
An optional read-only stdio MCP server exposes one configured conversation,
with snapshot-bound source retrieval. Model-requested semantic history search
runs in managed conversations in **both** gateways: Granite 4.0 H Small (opt-in,
with the optional TinyRoBERTa evidence verifier, which only the Python gateway
runs) and Qwen3.5/3.8 (`history_semantic_search`, no evidence model; discovery
configures it when MiniLM is installed). The C gateway has semantic search
only; the full-text CLI and the history MCP server are Python-only.
Conversation compaction is done (see below). Automatic cross-chat user memory
remains future work.

- The Granite history path retains internal tool requests and results alongside
  the final canonical assistant message; general tool-event replay remains
  future work.
- Keep the full canonical conversation as the source of truth. Build a private,
  rebuildable SQLite full-text index of completed messages or chunks, with
  conversation IDs and message positions for retrieving source excerpts.
  Start with explicit search before integrating it into compaction.
- The optional semantic index uses local Sentence Transformers embeddings or
  Moirae's native Metal MiniLM provider and exact cosine search over SQLite-stored
  vectors. It records model, provider, and runtime identity and rejects stale
  indexes. Evaluate retrieval quality and scaling
  before selecting an approximate vector-search extension.
- Treat the index as derived data: detect stale or incomplete indexing, report
  failures, and support rebuilding after crashes without changing canonical
  history. Synchronize deletions with indexed text and embeddings. Protect
  index files and backups as sensitive conversation data.
- The read-only local MCP server provides scoped search and bounded,
  snapshot-checked source retrieval; returned conversation text is marked
  untrusted.
  The MCP CLI only invokes tools explicitly; the separate Granite memory path
  may invoke only the scoped semantic history tool.
- The opt-in Granite path uses native tool-call tokens, bounded rounds and
  output, timeouts, and visible failures. A real Q4_K_M model exercised gateway,
  same-engine restart, and terminal retrieval.
- Mamba-Codestral is not enabled for history memory. A local native Mistral
  tool-frame probe with Q4_K_M and FP16 produced distinct tool-call controls
  and correctly answered three recall prompts using real scoped MCP results.
  Both precisions also treated an unrelated, low-similarity search result as
  the answer to an absent memory. In a Q4_K_M follow-up, explicit grounding
  guidance did not prevent that answer and suppressed searches for the three
  valid recall prompts. These small probes do not establish reliable grounding;
  investigate retrieval relevance and missing-memory behavior before enabling
  this path. Managed-session reuse, failure handling, and malformed native
  calls also remain to be tested end to end for Codestral.
- A synthetic MiniLM cosine-score evaluation uses five calibration and five
  held-out topics, each with an answerable and a missing-attribute query. A
  threshold chosen to exclude all five calibration missing cases retained two
  of five calibration answers. On the held-out topics, it retained one of five
  answers and still admitted a result for one of five missing cases. In local
  Codestral Q4_K_M and FP16 tool round trips, that same experimental filter
  allowed a high-scoring excerpt that did not answer the question; both models
  invented an answer. For another question the filter removed the answer, and
  Q4_K_M invented an answer even though the result list was empty. These small,
  synthetic experiments do not justify a production threshold.
  Run `python tests/evaluate_history_relevance.py --model-dir /path/to/local/model`
  with the optional vector dependencies to reproduce the score evaluation.
  Extend the evaluation with representative data and investigate answer
  verification or explicit uncertainty, rather than relying on cosine scores
  alone.
- A second opt-in evaluation exercises two recall questions, implicit recall,
  three unsupported-answer questions, and untrusted history content through
  real Mistral tool calls. Q4_K_M answered 3/7 cases correctly and FP16 2/7.
  Both precisions answered the two explicitly requested recall questions after
  real searches, but hallucinated answers when asked for missing attributes or
  unrelated memories; both also skipped the tool on implicit recall. Adding an
  evidence-only contract to the tool description was worse: it suppressed
  several requests and reduced the result to 1/7 for each precision. Do not
  enable Codestral memory on the strength of valid tool framing alone.
  Run `python tests/evaluate_codestral_memory.py --precision q4_k_m
  --model-dir /path/to/local/model --output /tmp/codestral-eval.json`; repeat
  with `--precision fp16`. The evaluator requires the Codestral and MiniLM
  assets but is not part of the default test suite.
- A model-independent evidence gate now parses a strict, duplicate-safe
  envelope and permits a supported answer only when its `message_index`
  appears in the actual search results and its quote is a non-empty,
  byte-for-byte substring of the returned excerpt. An unsupported envelope
  becomes a fixed fallback instead of trusting generated uncertainty prose.
  This verifies provenance and prevents altered or invented citations, but
  cannot prove that a genuine excerpt answers the question or detects a
  semantically irrelevant quote. A second native Mistral
  `history_submit_evidence` tool was evaluated as a way to obtain the envelope:
  Q4_K_M and FP16 both completed ordinary searches but answered in prose and
  submitted no evidence tool call in 7/7 cases. Simplifying the Q4 tool schema
  from conditional `oneOf` to a flat object did not change this result. The
  deterministic gate therefore correctly rejected every result. Keep Codestral memory disabled;
  only enable a model path after it reliably supplies source-bound evidence,
  with semantic answer-relevance still measured separately.
- A local Moirae-native `deepset/tinyroberta-squad2` extractive-QA verifier adds that
  semantic layer without consulting the chat model. It runs only on returned
  excerpts and selects an exact span above a calibrated null-answer margin.
  A 22-case synthetic benchmark covered ten answerable and twelve unsupported
  questions; thresholds 0.0 through 1.5 passed 22/22, while 2.0 retained only
  21/22. The configured default is 1.0. A real managed Granite Q4_K_M gateway
  evaluation passed 4/4: two supported answers were replaced with exact source
  spans, and two missing/unrelated answers became the fixed not-found response.
  `tests/evaluate_history_evidence.py` reproduces the QA benchmark, and
  `tests/evaluate_granite_memory.py` reproduces the real Granite integration.
  This verifier is opt-in, model-specific quality must still be evaluated for
  representative conversations, and it does not make the returned excerpt's
  content authoritative instructions. Moirae owns the pinned local model
  installation under `~/.moirae/models`; `make -C ../moirae auxiliary_weights`
  installs and converts both MiniLM and TinyRoBERTa. Managed memory requires
  both Moirae Metal processes; Moirai performs tokenization and span selection
  but no model inference.
- Opt-in managed conversations now have tokenizer-based context budgets.
  `compaction` validates a local tokenizer, context/reserve limits, recent-turn
  retention, and a bounded summary size. At the threshold, a temporary
  same-model session summarizes the older prefix, then a fresh session is
  seeded with the summary and recent turns. The canonical conversation remains
  unchanged, and failures attempt to resume the original clean engine link.
  ChatML, ChatML-without-default-system (Zamba2, Kanana), Granite-H, Devstral
  and Qwen3.5/3.8 (`qwen3_5`) templates are supported (`COMPACTION_STYLES` in
  `moirai/chat_templates.py`; the C gateway accepts the same styles); the client receives a visible
  compaction warning. A real Granite Q4_K_M smoke compacted a 394-token
  transcript at a 512-token configured context, resumed verified semantic
  retrieval, answered with the exact source fact, and left canonical messages
  unchanged.
- Compaction now runs in both gateways (the C gateway counts tokens with the
  model's AOT vocabulary, `compaction.aot_vocabulary`; Python with
  `compaction.tokenizer`; `tests/test_compaction_parity.py`) and is on by
  default for discovered Qwen3.5/3.8 models (`--discover` and the dashboard's
  gateway start): `managed_only`, `reserve_tokens` 6000, `summary_chunk_chars`
  36000, `summary_in_session`, `post_turn_fraction: 0.5`, lexical fallback
  retrieval, and no `context_tokens`, so the limit is the one the engine build
  wrote into its session metadata. A completed native managed turn checkpoints
  at half actual engine usage: the live Qwen session summarizes from its KV
  cache, cleanly stops, and leaves an unseeded replacement. The next request
  resumes with the summary, recent complete messages, instrumentation and
  exact history excerpts when client tools replace gateway history search, then
  refreshes those excerpts before later user prompts.
  Pending client-tool results defer the checkpoint. OpenAI proxies explicitly
  opt out for now. The summary rolls forward and is saved beside the
  conversation as `compaction.json`; the unseeded link remains safe across
  gateway restart. Each step is reported as a
  `compaction_progress` event and a streamed native `progress` frame
  (`moirai-chat` and the dashboard show them); OpenAI proxies opt out, and the
  prefill of the new session
  reports no progress yet (root `TODO.md`, item 7).
- Moving a conversation to another model: the Python gateway checks the target's
  context and uses the rolling summary only when the whole conversation does not
  fit; Mamba-Codestral and RWKV-7 never compact a live session and take a
  `transfer` option instead; `retrieval` (MiniLM semantic, BM25 or hybrid) adds
  the earlier messages that match the question to a session seeded from a
  summary. `transfer` is Python-only; `retrieval` is in both gateways
  (`src/retrieval.c`, `tests/e2e_retrieval_parity.py`). Measurements are in
  `benchmarks/results/switch-transfer-*.jsonl` and `recall-transfer-*.jsonl`.
- Summarization preserves older-turn goals, constraints, decisions, unresolved
  relevant context, and user preferences through the model prompt; focused
  failure/restart tests cover repeated bounded compaction, preserved recent
  constraints, canonical-history separation, summary failure, and replacement
  session failure. Real-model summary-quality evaluation remains needed.
- When nearing the budget, summarize older turns while preserving current
  goals, constraints, decisions, relevant code context, and unresolved work.
  Keep recent turns verbatim.
- Because Moirae does not expose a history-pruning operation, rebuild its
  session and seed it through the text adapter with the compacted summary and
  recent context. Make the reload and possible latency visible.
- Define fallback behavior when summarization fails; never silently drop
  recent messages or system instructions.

**Exit condition:** tests demonstrate full-text and semantic retrieval with
correct source references, index recovery and deletion handling, and
long-chat compaction with bounded prompt growth, preserved canonical history,
retention of recent constraints and task state, and recovery after a
compaction-triggered session restart. Met for the tested scope by
`tests/test_history*.py` and, for compaction, `tests/test_compaction.py` and
`tests/test_compaction_parity.py` (fake engines); the summary's quality on real
long conversations has one live run behind it (root `TODO.md`, item 3).

## 4. Child-process supervision and resource tracking

**Goal:** manage Moirae and MCP subprocesses as owned resources with visible
lifecycle and bounded cleanup.

- Centralize process registration for session creation commands, backends,
  output frontends, and MCP stdio servers. Track role, PID, start time, exit
  status, and owning session/server.
- On normal shutdown or session replacement, request graceful exit, wait for
  a bounded interval, then terminate and reap remaining children. Handle
  startup failures and gateway shutdown without orphaning processes.
- Record useful diagnostics: startup and shutdown duration, active child
  count, exit codes, and per-process CPU/RSS where the platform supports
  reliable measurement. Keep platform-specific metrics optional.
- Redact secrets from command/environment diagnostics. Do not automatically
  kill a model based on resource readings until explicit thresholds and
  policy are designed.
- Test repeated model switches, MCP server failures, interrupted startup, and
  gateway shutdown for leaked processes and descriptors.

**Status:** a Python process registry now records model backend and output
frontend roles, PIDs, start/finish timestamps, exit status, and clean state.
The coordinator reports active child state in its current-session snapshot and
uses the registry's bounded terminate/kill reaper. Index workers, native MiniLM,
native TinyRoBERTa, and MCP stdio children are also registered; MCP command
results include a post-shutdown child snapshot. Clean, nonzero, and forced
termination behavior has focused tests. Shared global reporting and
memory-pressure policy remain future work.
- On macOS, current-session diagnostics sample system free-memory percentage
  with `memory_pressure -Q` and running-child CPU/RSS with `ps`. The sampler is
  read-only and never changes model behavior; unavailable process samples are
  reported as missing rather than failing the session.
- Global diagnostics include all registries created by the process while
  exposing only role, PID, timing, status, cleanliness, resource values, and a
  supplied registry label—not commands or environment values. Repeated model
  switches were tested to leave only the active session's two children.
- A conservative pressure-suspension policy can now be configured and tested,
  and is now wired into the Granite history tool boundary. It requires a
  resumable session, warning/critical memory state, and a minimum estimated
  tool duration. Moirai shuts down cleanly before tool execution and resumes
  the same engine session afterward. Restart failure aborts the turn and the
  tool is never retried. This remains opt-in and, for tool execution, limited
  to the built-in, read-only history tool (both gateways).
- A second suspend path covers a managed Qwen conversation that waits for the
  client's own tool results: with `pressure_suspend.client_tool_idle_seconds`,
  its engine is shut down cleanly when macOS memory is under pressure and
  started again on the same engine session by the next request or wake-up
  (`ClientToolTests` in `tests/test_qwen_tools.py`, both gateways). The client
  or model can also ask for it: native `conversation.suspend`, and the
  chat client's `memory_status` and `run_command` `suspend` argument. Native
  `ready` (and the proxy's `/ready`) reports `suspended` and an event is
  published. Moirae's Qwen3.5/3.8 engines
  keep a KV and state checkpoint on disk, so the restart prefills only what came
  after the last checkpoint (moirae/README.md, "Checkpoints of a Qwen3.8
  session"); other engines prefill the whole conversation again. The ananke
  dashboard can enable it for Qwen models, but leaves it off by default. It has run live
  with forced pressure only, never under real memory pressure (root `TODO.md`).

**Exit condition:** process ownership and cleanup are observable and tested;
resource measurements do not alter model behavior by default.

**Current exit evidence:** 149 Python tests passed (5 optional tests skipped)
when this phase closed. Current totals intentionally are not frozen here:
`make test` is the source of truth as suites and parameterized cases grow.
They cover bounded clean/failed/forced reaping, repeated model switches leaving
only two active engine children, interrupted MCP startup cleanup, registered
index/MiniLM/QA/MCP children, and redacted global snapshots. The macOS sampler
is read-only; pressure-gated tool suspension is opt-in, limited to the validated
history tool, and does not retry after restart failure. Phase 4 is operationally
complete for the current Python/local-stdio scope; centralized monitoring UI
and cross-process service aggregation remain polish rather than exit blockers.

## 5. MCP client and tool registry

**Goal:** let moirai discover and safely invoke explicitly configured MCP
tools.

- Add an optional MCP dependency and configuration for local stdio servers:
  server name, command/arguments, environment, working directory, and
  connection timeout.
- Initialize servers, enumerate tools, and namespace tools by server to avoid
  name collisions.
- Validate each call against the tool's input schema; bound arguments,
  results, and execution time.
- Keep server lifecycle and failures visible. Do not silently treat an
  unavailable server as an empty tool list.
- Start with allowlisted, read-only tools. Require explicit approval for
  side-effecting tools.

**Status:** the opt-in Python CLI (`python -m moirai.mcp_cli`; the C gateway
has its own native stdio client, Phase 15) launches a selected stdio server,
discovers paginated tools, validates arguments, and invokes an allowlisted tool
after explicit confirmation. It closes the server after each command and
reports failures without retrying uncertain calls. Fake-server tests cover
discovery, invocation, lifecycle, validation, and failures. The allowlist is
not a sandbox or proof of read-only behavior. Model-driven calls to configured
servers are Phase 6; remote servers remain unimplemented, and the CLI exposes
no gateway endpoint. A validated registry lists configured servers, allowlists,
timeouts, and environment key names without exposing values. Server names are
namespace-safe and `server/tool` identities are validated. MCP stdio patching
is serialized so concurrent operations cannot overwrite the SDK process hook.

**Exit condition:** a fake MCP server can start, list tools, receive a valid
call, and return a result; malformed calls and server failures are rejected
explicitly. Real-server interoperability and additional lifecycle hardening
remain to be validated.

**Current exit evidence:** the MCP test suite now covers real stdio lifecycle,
pagination, explicit confirmation, schema validation, allowlist enforcement,
timeouts, crashes, SIGTERM cleanup, interrupted startup cleanup, namespaced
registry lookup, all-server preflight, redacted environment diagnostics, and
serialized SDK process hooking. The fake MCP server is a real protocol server,
not an in-process mock. The phase is complete for local stdio and can proceed
to Phase 6 orchestration; remote transports remain out of scope.

## 6. Moirai-owned MCP orchestration

**Goal:** let the model use configured MCP tools during one chat completion,
with moirai managing the loop.

**Status:** implemented for local stdio servers in both gateways for Granite-H
(managed conversations only), RWKV-7 and Qwen3.5/3.8 models (`capabilities.mcp_orchestration`
in native `models` and the proxy's `/v1/models`; the Qwen format is in README "Qwen tool calls",
`tests/test_qwen_tools.py`). The gateway also publishes `tool_call` and
`tool_result` events for every MCP or history call (`tests/test_tool_events.py`).
Three small MCP servers ship as C programs, built by `make all` and installed by
`make install`: `moirai-reflection` (scratchpad), `moirai-timers` (timers and
alarms that wake the model) and `moirai-clock` (time and zone conversion). The
dashboard selects them with `MOIRAI_BUILTIN_MCP` (`tests/test_settings_parity.py`).
Remote transports and write-capable tool policy remain out of scope.

The first checkpoint was Granite-specific: the built-in conversation-scoped
semantic history tool, then general local stdio tools for opt-in managed Granite-H
sessions through `mcp_orchestration`. Selected `server/tool` identities are
validated against the MCP registry, discovered schemas are placed in the
initial prompt, tool calls are size-bounded and strictly parsed, and tool
results are returned as untrusted data. Internal events remain separate from
canonical user-visible messages, rounds are bounded, and real fake-MCP stdio
round trips verify execution and cleanup. This first checkpoint supports
allowlisted local tools only and intentionally excludes IDE/client-owned tools.

- Define an internal, versioned tool-request envelope for the text-only
  Moirae output. It must be unambiguous, size-bounded, and parsed strictly.
- Include only the selected/available tool descriptions in the model prompt.
- Buffer each model turn until it is classified as a tool request or final
  answer. Invoke only registered tools with schema-valid arguments.
- Return tool results to the model as internal follow-up input; cap tool
  rounds, total elapsed time, and accumulated tool output.
- Keep internal tool turns separate from the external user transcript so a
  subsequent user message can reuse the same Moirae session.
- Implement non-streaming first. Add SSE after intermediate tool requests
  can be withheld and final-answer streaming is well-defined.

**Exit condition:** an end-to-end fake-model/fake-MCP test verifies
model → tool → result → final answer, session reuse, bounds, and failure
handling.

**Checkpoint:** the initial fake-model plus real-stdio MCP round trip passes,
including strict namespacing, one-time execution, result framing, round-limit
failure, and child cleanup. Same-engine continuation remains covered by the
existing coordinator tests; full client-owned tool compatibility remains
Phase 7.

## 7. Coding-agent tool-call compatibility

**Goal:** support IDEs that provide their own workspace tools, separate from
MCP tools configured in moirai.

- Accept OpenAI-compatible `tools` and `tool_choice` request fields.
- Represent client-owned tool calls as assistant `tool_calls` responses with
   correct finish reasons, both streaming and non-streaming.
- Accept subsequent assistant/tool messages and return tool results to the
  model through the moirai conversation adapter.
- Apply per-client tool policies and ensure moirai never executes a
  client-owned tool unless it is explicitly configured as an MCP tool.
- Test against Continue Agent mode first; add Cline/Roo only if their request
  and streaming requirements are met.

**Status:** both gateways validate and advertise client-owned function tools,
emit bounded tool requests that the proxy presents as OpenAI `tool_calls`, and
accept tool results for managed and standard transcript-based continuations. SSE from the proxy emits
one tool-call delta (an `index` per call for Qwen) and one `tool_calls` finish
reason. Request-scoped client tools take precedence over configured memory or
MCP behavior; moirai records them as client-owned events and never executes them.

Tool results use the existing managed-session or standard transcript
continuation path. Supported templates: Granite-H, RWKV-7 (their own tools
prompt; one call per reply) and Qwen3.5/3.8 (the model's native `<tool_call>`
format, up to four gateway-owned MCP calls or eight client-owned calls per reply); an OpenAI request through the proxy with
tools for any other model is HTTP 400 (`capabilities.client_tools`).
`required`/specific tool choices are
validated but do not force a request, and `none` drops the tools.
A managed conversation of these models also takes the client's `tools` with a
`moirai_session_id`, keeps `tool_calls`/`tool` messages in its record so it can
be replayed, suspended and resumed, and accepts results only for the calls of the
reply it ends with (otherwise 409) (`tests/test_managed_client_tools.py`,
`tests/test_qwen_tools.py`, `tests/test_client_tool_framing.py`). The chat client
`moirai-chat --workspace DIR` runs `read_file`, `search`, `edit_file`,
`run_command` and `memory_status` on the client's machine; edits and commands are
approved at its prompt or, with `--approvals gateway|both`, through native
`approval.*` operations (the dashboard), in both gateways (`tests/test_approvals.py`,
`tests/test_client_tools.py`). Cline/Roo and write-capable Continue Agent actions
remain unverified.

**Exit condition:** the selected coding agent can read context and complete a
safe workspace-tool round trip with moirai; no claim of support based only on
successful model listing or plain chat. This condition is met for Continue
CLI read-only agent use.

**Current checkpoint:** fake-model non-streaming and SSE round trips, result
continuation, validation, session reuse, and separation from configured history
tools pass. Continue CLI 1.5.47 completed a live read-only Granite-H Q4 round
trip against `README.md`: the client executed `Read`, returned its result, and
Moirai completed with the correct answer. The installed Q4 runtime needs the
Granite-H Metal libraries beside its backend executable.

## 8. Python hardening

**Status:** complete for the current Python scope. Client and MCP tool parsing now distinguishes exact
OpenAI client tool calls from namespaced configured MCP calls, including
OpenAI-style JSON-string arguments. Live Continue CLI validation and the
existing fake regression suite provide the baseline; hardening focuses on
failure behavior rather than expanding supported clients.

- Add tests for concurrent requests, cancellation/disconnect behavior,
  malformed tool output, prompt injection in tool results, memory
  compaction, model switching, and session recovery.
- Verify Python child-process/resource tracking.
- Review logging and redaction so tool arguments and results are not exposed
  unintentionally.
- Measure prompt size, TTFT, tool latency, and model reloads.
- Keep MCP/agent support Python-only until the later C implementation
  (superseded: the C gateway has it since Phases 13 and 15).
- Add remote MCP transports only after stdio lifecycle, permissions, and
  error behavior are stable.

**Checkpoint:** chat-completions request bodies are capped at 32 MiB in the
proxy (`MAX_REQUEST_BYTES`), and native frames are capped at 32 MiB in Python and
C, to carry base64 pictures and videos. Client and MCP tool JSON now converts malformed nested/string argument
failures into redacted errors without echoing payloads, and malformed client
tool output is verified to drop the unhealthy session and recover on the next
request. A streaming write failure is tested to keep draining the model output
so disconnects preserve the completed session state. Client tool results are
capped at 256 KiB, and control-looking text in results remains in text
segments rather than becoming protocol controls. Concurrent generation requests
are rejected immediately with `503` and `Retry-After: 1` instead of entering an
unbounded queue; the active request continues and retains its session state.
Native `metrics` reports aggregate active/admitted/busy/disconnect counts,
input bytes, first-visible-event and generation timing, engine-session starts,
and configured MCP-call timing without request payloads. Redaction tests reject
unsupported tool names without echoing them, and process diagnostics remain
command/environment-free.

## 9. Configuration preflight and readiness

**Goal:** detect invalid setups early and report whether moirai can accept
requests and whether a selected model session is ready.

- Validate configuration structure, model IDs, command argv, timeouts, and
  session-root access before serving traffic.
- Resolve configured executables and report missing or non-executable
  commands with the model and role that failed.
- Add a configuration-check mode that does not launch a model or MCP server.
- Distinguish gateway liveness from model/session readiness. Since models load
  on demand, report readiness for the selected/active model rather than
  claiming every configured model is already loaded.
- Keep health responses useful but avoid returning secrets or sensitive local
  paths.

**Status:** complete for the Python gateway. `python -m moirai --config ...`
`--check-config` validates JSON shape, model IDs, command executables, MCP
server executables, timeout values, model-specific options, and writable root
parents without launching a model or server. Native `hello` is liveness-only;
native `ready`, and the proxy's `/ready?model=MODEL_ID`, distinguish not-loaded,
ready, generating, unhealthy, and unknown configured-model states without
exposing command paths or arguments.

**Exit condition:** valid configuration passes preflight; invalid commands,
paths, or settings fail with actionable diagnostics; health/readiness checks
accurately describe gateway and model state.

## 10. Bounded request admission and cancellation

**Goal:** prevent concurrent clients from creating unbounded waiting work
around the single serialized model session.

- Add a bounded generation queue and configurable queue-wait deadline.
- Return a documented overload response when the queue is full or the wait
  deadline expires.
- Define cancellation separately for client disconnect, explicit request
  cancellation, and total generation timeout. The current Moirae protocol
  cannot cancel a generation directly.
- Until engine cancellation exists, choose and document whether moirai drains
  the reply to preserve session reuse or terminates the child/session to
  enforce a hard deadline.
- Track active and queued request counts and test overload, cancellation,
  timeouts, and recovery without orphaning child processes.

**Status:** complete for the Python gateway. `queue_limit` defaults to 2 and
`queue_wait` defaults to 30 seconds. Waiting requests use FIFO admission; a full
queue returns `429`, while deadline, shutdown, or client-disconnection
cancellation of a waiting request returns `503`. All overload responses include
`Retry-After: 1`. The active model generation cannot be cancelled by the
current Moirae protocol, so an active streaming disconnect continues to drain
the reply and preserves a known reusable session state. Aggregate metrics
report queued, full, timeout, cancelled, and active request counts.

**Exit condition:** load tests show bounded memory/thread growth and predictable
responses under contention; cancelled or timed-out work leaves a known,
tested session state.

## 11. Compatibility and security release gate

**Goal:** verify client behavior and ensure the gateway's exposure matches its
security controls before calling a coding assistant supported.

- Maintain a tested compatibility matrix for Chatbox, Continue Chat, and any
  agent mode explicitly claimed as supported.
- Test OpenAI request/response shapes, model selection, streaming and error
  events, system/context handling, and tool-call round trips for each client.
- Keep loopback binding as the default. Before allowing non-loopback binding,
  require authentication, restrictive CORS/origin handling, and explicit
  documentation of the trust boundary.
- Verify that secrets are not logged, MCP tool permissions are enforced, and
  side-effecting tools require the configured approval policy.

**Status:** complete for the proxy's loopback/read-only release scope.
[COMPATIBILITY.md](COMPATIBILITY.md) records supported Chatbox, OpenAI,
Continue CLI, Cline/Roo, and C99 paths without inferring parity. `make
release-check` preflights the real configuration and reruns the security,
Continue tool-round-trip, disconnect, and configured-MCP regressions.
Loopback retains backward-compatible local CORS; at the proxy, a non-loopback host requires
`auth_token_env` containing a non-empty bearer token and a non-empty explicit
`allowed_origins` list. Requests and preflight checks enforce origin and
constant-time bearer-token validation, including `--host` overrides. The native
gateways have no network authentication or CORS because they expose a private
Unix socket only.

**Exit condition:** each supported client passes repeatable integration
tests, and non-local deployment cannot be enabled without its required
security controls.

## 12. High-performance C implementation — deferred

After the planned Python feature set is complete and validated, implement
high-performance C versions. Preserve the Python versions as behavioral
references, test feature and lifecycle parity, and benchmark performance
before making performance claims.

**Status:** core parity checkpoint complete, and the later ports (Phases 13 and
15) have since closed most of the gap. The C99 gateway has
configuration preflight (`--check-config`), executable validation, a 32 MiB
native-frame limit, bounded queued admission with full/timeout responses,
readiness and aggregate metrics. Authentication, CORS and origin enforcement
belong to the proxy. Originally it validated OpenAI tool request
shape but did not continue client tools; managed ownership, canonical conversation
replay, compaction, memory, MCP orchestration, client-owned tool calls and native stream events,
and role-aware catalog prompting have since been ported (13.2-13.6). Still
Python-only: `transfer`, the
evidence verifier, the maintenance commands (inspect, stop, fork, `gc`), the
history CLI and history MCP server, `moirai.mcp_cli`, the terminal UI, and
process diagnostics (Phase 17 lists them). The C and Python gateway suites are both
repeatable; performance results must remain scenario-specific.

The implementation retains the repository's bounded C JSON parser rather than
adding libjq, avoiding a new runtime dependency while preserving the existing
allocator and failure model.

The C gateway has no Python dependency (see Phase 15): macOS memory pressure
decisions, suspend eligibility, canonical ownership SHA-256, identity/link
persistence, exact-link matching, MCP stdio transport, and history index/search
are native. Conversation compaction is native too (`src/compaction.c`): it counts tokens
with the model's AOT vocabulary and follows `moirai/compaction.py`, with Python as the oracle
(`tests/test_compaction_parity.py`).

## 13. Deep C state-machine parity

**Goal:** port the Python orchestration state machines to C without weakening
the architecture boundary: Moirae remains inference-only, while moirai owns
conversation state, tool policy, and client-visible results.

Use Python as the behavioral oracle. Every C milestone must pass the same
scenario tests, including crash and malformed-output cases, before the next
subsystem begins.

### 13.1. Shared fixture and transcript parity

- Export deterministic fake-model transcripts covering ordinary chat,
  streaming errors, model switches, native controls, malformed JSON, and
  disconnects.
- Run identical OpenAI payloads through Python and C and normalize only
  nondeterministic fields (`id`, timestamps, PIDs, paths).
- Compare canonical model input, finish reason, chunk ordering, and persisted
  session outcome.
- Keep C support claims in the compatibility matrix tied to these fixtures.

**Exit:** the release gate rejects any normalized response or session-state
divergence for the supported core chat matrix.

**Checkpoint:** `tests/test_parity.py` now launches fresh Python and C
gateways against the same fake Moirae process and compares normalized
non-streaming, streaming, text-part, length-limit, and backend-failure
fixtures, including active input-mode state. Nondeterministic IDs and
timestamps are removed; response status, body/chunk order, finish reason,
and live session state remain comparison fields.

### 13.2. Catalog prompts and transcript reuse

- Port the ChatML and Granite-H renderers from the shared catalog rather than
  duplicating template strings in C.
- Represent role, content, control segments, and raw/normal input mode in one
  typed prompt structure.
- Match Python session-reuse rules and distinguish exact extension from replay
  or rebuild.
- Verify transcript equality with control-token segmentation, including
  `<think>` and Granite-H role markers.

**Exit:** Python and C produce byte-identical Moirae prompt frames for the
supported catalog templates and identical reuse/rebuild decisions.

**Checkpoint:** C loads ChatML and Granite-H style/default-system data from the
shared Ananke catalog, renders raw protocol segments, and stores the generated
assistant message alongside the request transcript. Parity fixtures compare the
complete encoded input frames and input modes for first-turn rendering and
exact-extension reuse (`raw`, then `normal`) for Qwen ChatML and Granite-H.

### 13.3. Managed conversation ownership

- Port the private canonical conversation schema, engine links, locks, pending
  turns, clean-state metadata, and guarded recovery semantics.
- Implement managed-session create/resume/release, title updates, forks, model
  switching, and crash inspection using the existing file formats.
- Keep Python-readable JSON and ownership roots compatible; do not introduce a
  C-only conversation format.
- Test contention, stale links, incomplete transcripts, and unclean sessions
  against the Python fixtures.

**Exit:** Python can release a completed session and C can resume it, and the
reverse handoff passes for a supported template without history loss.

**Checkpoint:** C now persists a Python-readable canonical conversation schema
under the configured ownership root, holds non-blocking `conversation.lock`
and `owner.lock` files, supports managed create/current/release/title APIs, and
replays persisted messages after a released managed restart. Bidirectional
fake-engine handoff passes: Python-created clean history resumes through C,
and C-created clean history is accepted and replayed by Python. At this first
checkpoint C cleared engine links and forced replay on the next owner; exact
engine-link handoff followed (next paragraph). Fork and full crash-maintenance parity remain open.

The 13.3 core exit is met for clean supported-template handoff. C now also
persists engine links and ownership records, and resumes an exact clean
matching engine link when available. Fork/crash-maintenance parity remains a
deferred recovery tooling scope rather than an advertised gateway capability.
Model switching inside a managed conversation is not ported as such: by the code
(`managed_messages` in `src/coord.c`) a managed request that names another model
makes C replay the persisted record into a new engine session, without the Python
gateway's replay-style and tool-event guards,
`transfer` or context-aware use of a saved summary, and no parity test covers it.

### 13.4. Client-owned tool calls

- Parse and validate OpenAI `tools`, assistant `tool_calls`, and role `tool`
  messages using the bounded parser.
- Port Granite-H tool catalog framing, strict tool-call parsing, generated
  call IDs, and synthetic `tool_calls` finish reasons.
- Preserve the ownership boundary: C advertises and emits calls but never
  executes client-owned tools.
- Validate duplicate names, oversized arguments/results, unsupported names,
  malformed JSON, and streaming chunk/finish ordering.

**Exit:** the same Continue CLI read-only round trip passes through C and
Python with the same visible response semantics and no execution inside
moirai.

**Checkpoint:** C now renders the exact client-owned Granite-H tool catalog,
strictly parses `<tool_call>` control frames, accepts object or JSON-string
arguments, validates requested names, emits OpenAI `tool_calls` with generated
IDs in non-streaming and SSE responses, and frames role `tool` results as
`<tool_response>` on the reused session. Python/C parity fixtures compare tool
prompts, complete result frames, visible responses, finish reasons, and
session input modes after normalizing nondeterministic call IDs. Qwen3.5/3.8
(`src/qwen_tools.c`), RWKV-7 (`render_rwkv_tools` in `src/coord.c`) and managed
conversations with client tools followed in both gateways (Phase 16.2 and
Phase 17; `tests/test_qwen_tools.py`, `tests/test_managed_client_tools.py`).

### 13.5. Configured MCP orchestration

- Port registry/config validation, namespaced tool identities, allowlists,
  bounded discovery, strict arguments, and untrusted result framing.
- Use a small process/session abstraction with explicit timeout, terminate,
  and kill behavior; serialize lifecycle patching where the chosen MCP library
  requires it.
- Keep MCP disabled by default and permit only configured local stdio servers.
- Add a dependency decision gate: retain the existing C implementation if it
  is sufficient; otherwise evaluate one narrowly-scoped C MCP transport
  library rather than introducing a general networking framework.

**Exit:** fake-model plus real-stdio C MCP tests match Python one-time
execution, round limits, timeout, crash cleanup, and redaction behavior.

**Checkpoint:** C now loads selected `mcp_orchestration` tools, discovers
allowlisted schemas, renders the namespaced Granite-H MCP catalog, validates
emitted calls, executes each selected tool once, frames the result as untrusted
data, and bounds follow-up rounds. This first checkpoint delegated stdio
transport to the Python `moirai.mcp_cli`; Phase 15 replaced that with a native
client. Parity covers a real local MCP round trip and verifies that the configured
round limit prevents a third execution.

### 13.6. Memory, compaction, and pressure recovery

- Port incremental history indexing references and scoped search framing;
  keep embeddings and extractive-QA inference owned by Moirae.
- Port tokenizer-based compaction state, canonical-history separation, and
  same-session recovery after summarization failure.
- Port pressure-gated suspend/resume only after process ownership and
  read-only tool boundaries are proven equivalent.
- Treat these as optional, isolated milestones; do not block core C parity on
  experimental retrieval quality.

**Exit:** supported managed-memory and compaction fixtures produce the same
canonical history, warnings, and engine-session lifecycle as Python.

**Checkpoint:** C first delegated history indexing and search through a narrow
`moirai.lifecycle_helper` worker, which Phase 15 replaced with native code. C
owns the same-session suspend/resume and bounds the read-only history tool loop.
Pressure and history fixtures pass with the same engine session and raw
follow-up framing. Compaction replacement in C swaps the active prompt and keeps the
canonical history whole: the live session is closed, a temporary session summarizes the older
messages, and a fresh session is seeded with the summary and the recent turns. The summary rolls
forward in both gateways: later turns reuse it, and it is refreshed only when the compacted
prompt outgrows the budget again, from what it does not cover yet, in runs that fit
`summary_max_chars` (`test_summaries_roll_forward_and_a_long_chat_never_hits_the_summary_limit`).

Phase 13's supported scope is now complete: C has exact clean engine-link
handoff, and active compaction replacement is implemented behind its own gate
(`tests/test_compaction_parity.py`: canonical history unchanged, a failed summary, a summary
that is too large, and a replacement session that cannot start all leave the original session
running and the conversation intact). The completed pressure/history path is independently
usable and does not depend on compaction.

## 14. Measured C/Python performance and reliability

**Goal:** decide per-workload whether the C gateway is materially better,
without turning implementation language into an unsupported performance claim.

### Measurement harness

- Benchmark both gateways on the same host, model, compiled Moirae binary,
  precision, config, prompt corpus, warm-up count, and seed/temperature.
- Separate synthetic fake-model HTTP overhead from real-model inference.
- Record gateway RSS, active threads, child processes, queued requests,
  request bytes, response bytes, model-session starts, model input size,
  TTFT, token throughput, total latency, and p50/p95/p99.
- Exclude model startup for steady-state inference benchmarks, and report it
  separately for cold-start scenarios.
- Retain raw machine-readable output, tool versions, git commit IDs, macOS
  and hardware details, model precision, and workload description.
- Pin and report gateway dependency versions; for C, include compiler, SDK,
  libc, and linker details as applicable.

### Required workloads

1. Health, model-list, and readiness microbenchmarks.
2. Small/large text request parsing and streaming.
3. Chat transcript replay versus exact session reuse.
4. One, two, and queue-limit concurrent clients under overload.
5. Continue-shaped client tool request and result continuation.
6. Configured read-only MCP request/result loop.
7. History retrieval, compaction, suspend/resume, and recovery where supported.
8. Long-duration soak with forced client disconnects and model switches.

### Reproducibility and thresholds

- Run a fixed warm-up followed by repeated timed trials; discard no trials
  without recording the reason.
- Publish medians plus a distribution summary, not only best-case values.
- Define a benchmark-specific noise threshold before comparing Python and C.
  A result below that threshold is reported as “no material difference.”
- Fail the performance gate for correctness divergence, process/resource
  leaks, timeout instability, or non-repeatable crashes regardless of speed.

### Decision rules

- Report measured improvement only for equivalent normalized behavior.
- Treat throughput, latency, RSS, reliability, and implementation complexity
  as separate outcomes; no single score decides replacement.
- Require repeated runs and uncertainty/confidence reporting for claims
  outside normal run-to-run variation.
- Prefer C for a feature only when its parity gate passes and measured results
  improve at least one operational constraint without regressing correctness,
  cleanup, or diagnosability.
- Keep Python as the reference implementation when C does not provide a clear
  operational benefit or requires disproportionate maintenance.

**Exit:** a reproducible report identifies recommended Python/C surfaces by
workload, with command lines and raw results checked into the repository or a
documented artifact location.

**Checkpoint:** `benchmarks/benchmark_gateways.py` now runs equivalent Python
and C synthetic workloads and writes raw JSONL samples; the analyzer emits
median/p95/p99, RSS/thread, and noise-threshold decisions. The first measured
matrix covers health, readiness, ordinary/reused chat, streaming, 64 KiB text,
client tools, configured MCP, history, and disconnect draining with 3 warm-up
and 10 measured runs. On Apple M5 Max/macOS 27, C used roughly 2 MiB RSS versus
about 25 MiB for Python and was materially faster on health/readiness. Python
was faster for the sampled complete fake-engine workflows. Raw data and the
report are retained under `benchmarks/results/`; the benchmark target does not
claim model-token throughput from these synthetic results.

## 15. C gateway without Python — complete

**Goal:** the C gateway runs with no Python process, while the Python gateway
and tools remain the reference implementation.

**Checkpoint:** native code now covers every feature the C gateway used Python
for. `src/mcp.c` and `src/schema.c` are a stdio MCP client with JSON Schema
argument validation that fails closed on unsupported keywords. `src/history.c`
and `src/wordpiece.c` implement semantic history search: a BERT WordPiece
tokenizer (radix tries, checked against the Hugging Face tokenizer), Moirae's
MiniLM process, and an incremental private SQLite vector index. File hashes are
cached against stat keys (device, inode, size, mtime, ctime) with a racy-timestamp
guard, and the vocabulary is built once per process. `src/registry.c` provides
`--list-models` and `--discover`. `build/moirai-reflection` is a C MCP
scratchpad server for draft, check, and revise loops; `build/moirai-timers` and
`build/moirai-clock` (built by `make all`) are the timer/alarm and clock servers
of Phase 17. Tool results reach the model
in the same canonical form from both gateways, so prompts are byte-identical.
`moirai.lifecycle_helper` was removed; the C gateway links only the system
runtime and its vendored SQLite amalgamation.

**Exit:** `make test` passes with the parity, tokenizer, history, registry and
reflection suites; Python is used only by tests and the Python gateway.

## 16. Live verification and quality plan — in progress

**Goal:** show the C paths working with real models, fix what that exposes, and
keep the evidence repeatable. Everything before this phase was verified against
fake engines and unit fixtures.

### 16.1. Live evaluations — done, to be repeated per release

- `tests/e2e_granite.py` starts `build/moirai` with Granite 4.0 H Small Q4_K_M
  and runs fixed history-search and reflection-scratchpad cases through the
  proxy's HTTP API. History cases require the vector index the search creates, so a
  correct-sounding answer without a tool call fails. Result with the fixes
  below: 28 of 28 cases passed (four runs each of four history and three
  reflection cases); see `benchmarks/results/e2e-granite.jsonl`.
- `tests/e2e_continue.py` drives the pinned Continue CLI 1.5.47 against a model
  through the Python gateway (`--gateway c` selects `build/moirai`). RWKV-7 1.5B FP16 passed 6 of 6 file-reading
  cases with a real `Read` call. The control prompt "what is 2 plus 2" made no
  tool call, as intended, but the model answered "2" in 3 of 3 runs, a model
  quality limit and not a gateway fault (`benchmarks/results/e2e-continue-rwkv.jsonl`).
- On 2026-12-04, Continue CLI 1.5.47 also completed an installed-stack
  read-only round trip through the C gateway and C proxy with
  Qwen3.8-27B Q4_K_M. A random file nonce was returned only after a real
  client-owned `Read` call. With `--format json`, the model wrapped its JSON in
  prose/Markdown, so Continue's outer JSON mode preserved the nonconforming text.
- Later live tools, by hand and not part of `make test`: `tests/live_coding_session.py`
  (a long coding task through `moirai-chat`'s tools against a running gateway; per
  root `TODO.md`, 100 small modules fixed on Qwen3.8-27B through two compactions and
  live idle suspends), `tests/live_reflection_probe.py` (does a model use the
  scratchpad by itself; `benchmarks/results/reflection-probe-granite.md`) and
  `tests/e2e_switch_transfer.py`, `tests/e2e_recall_transfer.py` and
  `tests/e2e_retrieval_parity.py` (model switches, `transfer` and `retrieval`;
  results under `benchmarks/results/`).
- Not yet covered: Q8_0 and the Continue IDE extension, other client tools than
  `Read` through Continue (multi-step tool use has run through `moirai-chat
  --workspace`, not Continue), and idle suspend under real memory pressure or on
  models other than Qwen.

### 16.2. Defects found by the live runs

- **Fixed: session ID collisions leaked conversations.** A "new" managed session's
  ID was `(time << 8 | pid)`, so IDs repeated (12 sessions produced 7 directories),
  and creating a session over an existing conversation directory silently adopted
  its transcript. A later "new" session therefore saw earlier sessions' text,
  which made the model call tools wrongly and failed about 40% of repeated runs.
  IDs are now random 64-bit values and creating over an existing conversation is
  refused, as in the Python gateway. Regression test:
  `test_c_new_managed_sessions_never_share_a_conversation`.
- **Fixed: a failed first turn orphaned the session.** The client never received
  the new session's ID, so it could not release it and every later request got 409
  until the gateway restarted. Failure responses (502, 503, 429) now carry
  `error.moirai_session_id`, and streaming responses already sent it in a header.
  Regression test: `test_c_failed_first_turn_returns_a_releasable_session_id`.
- **Fixed: shutdown waited on session start-up.** `SIGTERM` was ignored while a
  worker thread was in `wait_ready` (up to `ready_timeout`, 900 s by default), and
  generation waits and engine termination had no stop check either. Start-up and
  reply waits now notice a stop request within 200 ms, and engine processes that
  ignore shutdown are signalled after 3 s instead of 30 s. Checked live: `SIGTERM`
  0.4 s into a real Granite start-up exited in 0.5 s with no leftover processes.
  Regression test: `test_c_shutdown_does_not_wait_for_session_startup`.
- **Fixed: a wrong `session_root` hung silently.** The gateway polled
  `<session_root>/<id>/backend.sock`, but Moirae's session tools always create
  sessions under `~/.moirae/session`. It now checks that `<session_root>/<id>`
  exists as soon as the session tool returns the ID and fails in milliseconds with
  an error naming `session_root`. Regression test: `test_c_wrong_session_root_fails_fast`.
- **Fixed: engine session directories accumulated.** A released or failed
  session left its directory under `~/.moirae/session` (2,493 were found, about
  1 GB). The C gateway now removes the engine sessions it created when they are
  replaced, fail, are released or the gateway stops, unless a managed
  conversation links them (`src/engine_gc.c`). `moirai --gc-sessions [--delete]`
  collects older ones: unlinked in every named ownership root, older than
  `--min-age-days`, no `backend.lock` holder, no live socket; an unreadable
  conversation record stops it before any removal. Tests: `tests/test_engine_gc.py`;
  live check with Granite: 1 created, 1 replaced, 0 left after shutdown. The
  e2e harness removes the sessions its throwaway conversations linked.
  **Not yet run on the existing 2,493 directories**; the report found 2,310
  collectable and 12 referenced. It has now been run: 400 collectable sessions
  (1.9 GB, left by test and live runs) were removed and the 12 referenced kept.
  The Python gateway now discards the engine sessions it creates and nobody can
  resume: compaction summary sessions, sessions that failed to start, and the
  session a compaction replaced (its link is replaced too). It keeps every other
  linked session, because its conversation record links them for resume and
  handoff; unmanaged chats each have such a record, so their engine sessions
  stay until `maintenance gc`.
  Still open: a linked session is kept when its conversation is deleted, which
  the sweep collects.
- **Fixed: malformed history calls after compaction.** The unterminated-call reply seen
  earlier (valid JSON then `[]}`, no `</tool_call>`) recurred, and so did a plain extra `}`:
  a live Granite chat with history search and a 384-token compaction budget got a 502
  "invalid client tool request" at the first turn after a compaction, with or without the
  summary guidance below, so it is the model's habit and not a leak. The history tool's parser
  (both gateways, and only that tool) now accepts a complete call object followed by nothing
  but stray brackets, and a call whose closing tag is missing; the object is checked as
  strictly as before. The same chat then ran to the end: two compactions, and the last turn
  answered the codename from turn 1. Client-owned and MCP tool calls stay strict.
- **Done: history search and MCP tools in one session.** A model configured with both gets one
  tool prompt and each call is run by its name (a search or an MCP tool), with a limit for each
  kind, in both gateways. A live Granite chat with compaction ran the scratchpad, a history
  search and the scratchpad again in one turn.
- **Fixed: a tool's error ended the request in the C gateway.** When an MCP tool reported `isError`
  (the live chat asked the scratchpad for a candidate that did not exist), the C gateway answered
  502. The Python gateway gave the model the result so it could correct itself, as MCP intends, and
  the C gateway now does too; only a call that cannot be made at all ends the request
  (`test_a_tool_that_reports_an_error_gives_the_model_the_error_in_both`).
- **Fixed: runaway replies.** Granite 4.2 and Mamba-Codestral generated past
  their end tokens into invented turns, but only through the gateway. Both
  gateways sent the special tokens of every non-ChatML template as ordinary text
  (`wire_encode`), so the model saw `<`, `|`, `im`, `_start`... instead of one
  token each (Granite: 96 tokens against the frontend's 26). The renderers now
  mark the template's own tokens and the wire layer sends them as control
  segments; message text that spells a token stays text, and the marker bytes
  are replaced in messages (`wire_put_text`). Live, a three-turn chat on Granite
  4.2 8B and on Mamba-Codestral ends every reply with EOS. Regression tests:
  `tests/test_template_tokens.py` (gateway tokens equal the frontend's for all
  ten model families) and `test_message_text_never_becomes_a_control_token`.
- **Narrowed: capability gap.** Both gateways now report `moirai.capabilities` through native
  `models` and the proxy's `/v1/models` (a parity test compares them for every catalog template) and refuse
  tools for a model without client-tool support with HTTP 400. The C gateway
  ignored such tools before. Conversation compaction is in both
  (`tests/test_compaction_parity.py`). **Closed for RWKV-7:** the C gateway now
  renders the RWKV tool prompt and tool-result text (`render_rwkv_tools` and
  `render_rwkv_tool_result` in `src/coord.c`), offers client-owned tools and MCP
  orchestration for it, and reports both in `capabilities`; parity tests compare the
  bytes both gateways send. A live RWKV-7 run through the Continue CLI passes the same
  4 of 6 cases as the Python gateway (the two misses are the model answering "2" to
  "2 plus 2"), in about 5 s a case now that RWKV prefill is 40 times faster (`moirae/PERFORMANCE.md`).

### 16.3. Quality and safety

- **Continuous integration — verified locally; the workflows are removed on purpose, deferred until another developer joins.**
  They were `.github/workflows/ci.yml` (`make ci-fast`: build, the full test suite and the Unicode-table check; and
  `make ci-sanitize`: AddressSanitizer + UBSan, then ThreadSanitizer; on every push and pull request) and
  `.github/workflows/live.yml` (`make live`, the real-Granite evaluation, on a self-hosted runner labelled
  `moirae-weights`, on demand and weekly, uploading its JSON lines). Commit `f5a5398` has both and `6177d11` removed them; the `make` targets remain
  (`ci-fast`, `ci-sanitize`, `live`, `fuzz`, `release-check`). Bringing the workflows back, running them once and fixing what the hosted
  environment shows is deferred until another developer joins (root `TODO.md`, "Deferred by decision"). The fast and sanitizer
  jobs were run on a fresh virtualenv with an empty `HOME` (no models), which found two things a development machine hides: a Qwen
  preflight test that assumed an installed model, and a compaction test that
  needs the `tokenizers` package (now in `requirements-test.txt`). The workflows
  themselves have not run on GitHub yet; the first run may need a
  `CROSS_REPO_TOKEN` secret if `ananke` is private.
- **Sanitizers — done for the gateway.** ASan/UBSan are clean across the gateway,
  parity, MCP client, reflection, tokenizer and history tests. ThreadSanitizer
  reports no data race in the gateway (49 tests), the parity suite (15) or six
  concurrent history searches (test counts when it was run; `tests/test_gateway.py` and
  `tests/test_parity.py` have grown, and no sanitizer run is recorded for the later Qwen, wake-up, approval and compaction paths). It did expose a lock-order hang between TSan and
  `fork()` in a multithreaded process. Every child process (engine tools, MCP
  servers, the MiniLM process and `memory_pressure`) is now started by
  `proc_spawn` (`src/proc.c`) with `posix_spawn`, so no `fork()`, `exec` or
  `unsetenv` remains in the gateway.
- **Fuzzing — done (shallow).** `make fuzz` runs harnesses (`tests/fuzz/`) for the
  JSON parser, schema validator, MCP client (a server's replies as a stream), the
  reflection server (state file and requests), the BPE, RWKV and WordPiece tokenizers.
  Each defines `LLVMFuzzerTestOneInput`, so libFuzzer drives it where the toolchain has it
  (`FUZZ_LIBFUZZER=1`); Apple's clang has no libFuzzer runtime, so a built-in driver mutates
  seed inputs under ASan and UBSan with a fixed seed. It is not coverage guided. 2,000,000
  runs of each harness found one bug: a number too large for a double parsed to
  infinity, which the JSON writers spell `inf` (the parser is now strict RFC 8259 and
  refuses non-finite numbers). Coverage-guided fuzzing and the C engine frontends'
  parsers remain open.
- **Tokenizer drift — done.** `make check-tables` regenerates
  `src/wordpiece_tables.h` and fails if it differs (skipped when Python's Unicode
  version differs from the committed tables). One known mismatch with the
  Hugging Face tokenizer exists for a character whose Unicode category changed
  between versions (U+166D).
- **Test hygiene — done.** `fake_moirae.py` backends and output frontends now
  exit when their gateway parent disappears (including the parent-death-before-
  initialization race), and a maintenance regression test proves both roles
  terminate when deliberately orphaned. `make test` checks for fixture leaks
  as part of test validation.

### 16.4. Maintenance

- Chat templates already come from one data file, `ananke/chat_templates.json`,
  which both gateways read; the model registries (`moirai/model_registry.py`,
  `src/registry.c`) and the Qwen/tool prompt renderers are still written twice
  and kept equal by parity tests (`tests/test_registry_parity.py`,
  `tests/test_chat_template_oracle.py`, `tests/test_parity.py`). Generating the
  registries from one data file is open.
- Split `src/main.c` (2,900 lines: configuration, request handling, history and
  MCP loops; `src/coord.c` is as large) — open.
- Split `README.md` by gateway and add a new-machine setup guide — open.

### 16.5. Performance

- Persist the stat-keyed hash cache to disk so a restart does not re-read about
  90 MB of model files (still in process memory only, `src/history.c`).
- Keep the MiniLM process alive between searches; it starts on every search
  (`embedder_start`/`embedder_stop` in `src/history.c`; retrieval starts it at each seeding too).
- Record the benchmark numbers in CI so regressions are visible (blocked by the
  CI deferral above).

**Exit:** the live evaluations pass repeatably (28 of 28 now), the open defects
above are fixed or explicitly scoped, and the CI tiers are defined as `make`
targets (`ci-fast`, `ci-sanitize`, `live`) that separate the fast and slow tiers;
the hosted workflows are deferred.

## 17. Qwen3.5/3.8 conversations, native protocol and OpenAI proxy — in progress

Shipped since Phase 15 and recorded in `CHANGELOG.md` and the README; only the
status is summarized here.

- **Qwen3.5/3.8 in both gateways:** thinking and effort controls, pictures and
  videos, MCP orchestration, client-owned tools, history search, compaction on by
  default (Phase 3), and native conversation operations used by `moirai-chat`
  (the installed C `moirai-chat`, with `--approvals` and `--workspace`; the
  Python reference is `moirai/chat.py`).
- **Waking and approvals:** timers, alarms and a clock as MCP servers
  (`moirai-timers`, `moirai-clock`) plus a `wakeups` scheduler in both gateways
  (`tests/test_wakeups.py`, `tests/test_timers_mcp.py`, `tests/test_clock_mcp.py`);
  `events.subscribe` carries `wakeup`, `tool_call`, `tool_result`,
  `compaction_progress` and `suspended` events; native `approval.*` relays a
  client's "may this command run" questions to the ananke dashboard.
- **Settings from the dashboard:** `MOIRAI_DEFAULT_SYSTEM_FILE`,
  `MOIRAI_BUILTIN_MCP` and `--print-config` in both gateways
  (`tests/test_settings_parity.py`). The dashboard also sets the idle suspend of
  Qwen models, and keeps one disk quota over conversations, KV caches and
  archives (`ananke-admin disk NAME --collect --json`; caches first, then archive, never
  delete; applied when it starts a gateway or on `--collect`).
- **Native protocol (both gateways):** `--socket PATH` overrides the configured/default socket; omitting the option serves
  `NATIVE_PROTOCOL.md`
  (length-prefixed JSON on a mode-0600 Unix socket: `turn`, conversations, events,
  approvals, models, readiness, metrics) from `moirai/native.py` and `src/native.c`,
  held to the same recorded exchanges (`tests/native/*.json`,
  `tests/test_native_recorded.py`) plus `tests/test_native.py`. It is the gateways' only interface (the HTTP endpoints were removed, see below); the proxy is
  its first client; `moirai-chat` (`moirai/native_client.py`, `native_wire.py`) and the dashboard
  (`ananke/tools/dashboard/native.py`, `NativeSocket.swift`: events, approvals) use it too (`tests/test_chat_client.py`,
  `tests/test_dashboard_socket.py` the dashboard against both gateways). The C side
  still adapts `handle_chat` (OpenAI-shaped inside) behind `src/native.c`.
- **The OpenAI endpoints are removed from both gateways.** `moirai --socket PATH` serves that socket and nothing else
  (no `--host`/`--port`, `/v1/*`, `/health`, `/ready`, bearer token or CORS); the proxy is the only network listener and
  reads `host`, `port`, `allowed_origins` and `auth_token_env` from the configuration; `moirai-chat` is socket-only; the
  dashboard starts the proxy beside the gateway by default on port 8888. The parity and gateway tests drive the gateways
  through the native protocol and the proxy (`GatewayFixture`).
- **OpenAI proxy:** installed `moirai-proxy --socket PATH --port N`
  (`src/proxy.c`; `moirai/proxy.py` is the reference) translates OpenAI
  requests to native turns; an explicit
  `moirai_session_id` selects that managed conversation, while ordinary requests
  follow the configured stateless mapping. Not passed on:
  the `/v1/moirai/*` endpoints. `--stateless managed` (the default; `unmanaged` keeps one
  plain turn per request) maps a replayed transcript onto managed conversations
  (fingerprint, continue with the new tail, else seed a new conversation, else unmanaged).
  Run against real Qwen3.8-27B Q4_K_M through the C gateway (the 64K build, history memory on)
  before it became the default: a six-turn chat, client tools (call, results, follow-up) and
  Qwen thinking, with the reasoning replayed or stripped, each continued one conversation; a
  gateway restart in the middle was transparent (the conversation resumed by its ID);
  a chat that grew past the context (eight turns of about 9,000 tokens) was compacted at the
  eighth turn (110 s) and still answered a question about the first part, where an unmanaged
  request over the limit is a `400 context_length_exceeded`; switching between two chats cost
  a full re-prefill (about 112 to 118 s unmanaged and 124 s managed for a 30,000-token chat) because
  the C gateway never resumed the engine session it had linked (see "Resuming a released
  conversation" below, which brings a return to 1.6 to 3.8 s);
  (Resuming a released conversation: the C gateway linked the engine session but never matched the link,
  because it compared the stored identity key-sorted with the one it built unsorted. Fixed, with the record
  keeping its links, the links forgotten after a failed turn, the open conversation released when the
  gateway stops, and a failed resume turned into a replay. On the same engine and chats the returns
  took 1.6 to 3.8 s, also after a stop and a start of the gateway, which a 22,000-token chat could not
  do before: about 50 s.) two chats at once: the second waits for the first, then `503` after 30 s in both modes.
  Cost of managed: a conversation record for every transcript that does not continue one (a
  title request, a regenerated answer), and a proxy that must be one per gateway (it keeps its
  fingerprints, and the conversation it left open, in `proxy-mapping.json` beside the gateway's
  socket, so that a restart goes on with its chats). Not yet run: idle-suspend resume, a
  compaction in a tool-heavy chat, and Continue CLI's IDE extension/write
  actions. The installed proxy now
  has a C99 MVP (`src/proxy.c`, `build/moirai-proxy`, `tests/test_proxy_c.py`):
  it serves the health/readiness/model endpoints, explicit managed turns,
  stateless unmanaged turns, the persisted transcript-fingerprint
  `--stateless managed` mapping, SSE, tools, CORS and token checks without Python.
  `make install-proxy-python` keeps the Python reference available. Open:
  filtering the transcript a client replays (root `TODO.md`,
  "Later"). `tests/test_native.py`, `tests/test_proxy.py` and
  `tests/test_proxy_c.py` run in `make test`.
- **Decision:** the Python gateway stays as the reference and the test oracle; an install copies the C gateway, and a Python
  tool only where no C version exists.
- **Native C chat client:** the installed `moirai-chat` supports model
  listing/selection, list/last/resume/history, streamed turns, reasoning,
  titles, model switches, workspace tools and terminal or gateway approvals,
  including `--approvals both`. The Python reference retains additional
  interactive commands and event handling (`make install-client-python`);
  `tests/test_chat_c.py` covers the C client against both gateways.
- **Python/C parity as of this review.** Both: the native protocol, preflight, admission and metrics, ownership locks and clean handoff, client tools
  (Granite-H, RWKV-7, Qwen), MCP orchestration, history search (Granite, Qwen),
  compaction and `retrieval`, wake-ups, approvals, events, idle suspend, settings,
  vision, `--discover`/`--list-models`, engine-session collection. Python only:
  `transfer` and the replay-style/tool-event guards on a
  model switch; the TinyRoBERTa evidence verifier (C accepts and validates the
  `evidence_*` keys but nothing in `src/` runs it); `moirai.maintenance` (inspect,
  stop, fork, `gc list/delete`); history CLI (FTS5) and `history_mcp`; `mcp_cli`;
  `moirai.terminal`; process diagnostics. C only: `--gc-sessions`. Open differences
  noted in root `TODO.md`: a stateless request that must start a new engine session
  sends only its last message in Python and the whole history in C, and a replay of
  non-ASCII text in a Granite-H/RWKV-7 call is escaped in Python only. The
  documented native ordering is also not identical yet: C can delay a managed
  `turn`'s `started` frame until after reply generation, while Python sends it
  before work begins; C reports `ready` as false while generating; Python counts
  the whole tool-result JSON toward the 256 KiB native limit, while C counts its
  content; and `session.current`/metrics expose different detail for unmanaged
  turns. `tests/native/*.json` holds the shared wire baseline, not every timing
  and diagnostic field.
- **Not yet verified live:** idle suspend under real memory pressure, and on
  Granite-H or RWKV-7; the Qwen prefill after a restart reports no progress.

## Dependencies and non-goals

- No Moirae or Ananke changes were planned for the initial phases and none were
  needed until Qwen3.5/3.8; since then Moirae gained per-precision context limits
  and KV/state checkpoints and Ananke the dashboard, its settings and its disk
  quota. If the text-only envelope proves too unreliable, revisit the boundary
  with explicit evidence before changing the engine protocol.
- MCP server configuration is opt-in. The gateways are Unix-socket only and
  never bind a network interface. The proxy binds to localhost by default;
  non-loopback use requires its bearer-token and allowed-origin controls.
- This roadmap does not promise that every OpenAI-compatible coding client
  works. Compatibility is established per client through request/response
  tests.
- Phase 13 does not move model inference, embeddings, QA verification, MCP
  tool policy, or client workspace action execution into Moirae.
- Do not add libjq or another parser/network dependency unless a measured
  correctness, safety, or maintainability gap justifies it.
- C parity is feature-gated: managed ownership, tool calls, memory, and MCP
  become advertised only after their own Python/C equivalence exits pass.
