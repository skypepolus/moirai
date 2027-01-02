# Changelog

## Unreleased

### Added (Gemma 4 31B text)

- `gemma-4-31b` is now served as a text-only model in Q8_0 and Q4_K_M:
  an AOT converter for `google/gemma-4-31B-it`, Metal engines with
  chunked prefill and single-token decode over per-layer KV caches
  (8192-token context cap), a UDS session backend with sampling, BPE
  frontends using the canonical Gemma 4 chat template, and registry
  entries in both gateways. Precision parity was verified against an
  FP16 CPU oracle and the Hugging Face reference; the Q8_0 engine
  matches the oracle to <=3% relative L2 per layer and Q4_K_M
  reproduces the Q8_0 greedy decode chain. Vision and audio towers
  remain out of scope for this release.

### Changed (reply inactivity and progress)

- Both gateways stop stalled replies after 10 seconds without progress,
  including before the first token. Advancing prefill or replay and actual
  reply output keep a turn alive regardless of its total duration.
- Both chat clients show prefill and replay percentages in place on a
  terminal, including when the gateway resubmits a whole conversation.

### Added (Muse W4A8)

- Python and C discovery offer `muse-glimmer-1.5-30b-w4a8-q4_k` after the
  other two Muse profiles when its runtime is installed. It multiplies INT8
  activation codes by the INT4 weights, as Meta's engine does: prompts are
  about 1.6 times as fast and the output is further from the reference. It
  shares the ordinary assets, multimodal template, 1M context and client
  tools, with its own sessions and checkpoints.

### Added (Muse KIVI-8 G128)

- Python and C discovery offer `muse-glimmer-1.5-30b-kivi8-g128-q4_k`
  alongside ordinary Muse when its runtime is installed. It shares the
  ordinary assets, multimodal template and 1M context, with independent
  checkpoint, fork and client-tool rollback state. Ordinary Muse stays first.

### Added (stop a model upon every turn)

- A new `pressure_suspend.client_tool_stop_on_every_turn` policy stops a managed
  conversation's Qwen engine after every completed turn, tool calls or not,
  resuming from its checkpoint on the next message. The ananke dashboard
  exposes it as **Stop a model upon every turn** (terminal `Y`,
  `stop-on-every-turn NAME on|off`); both Python and C gateways implement it.

### Added (C chat: non-blocking turns and read-only `/web` UI)

- The C `moirai-chat` now drives a turn as a state machine over the
  non-blocking `chatframe` step functions, multiplexed with stdin and a new
  web server in one `poll()` loop. `/web [PORT]` (default 28888, loopback
  only) prints the URL and a single-use OTP that expires after 10 minutes
  and serves a read-only page mirroring the shared conversation: history,
  state, transcript, and live events over server-sent events. Sending
  messages and approving tools remain terminal-only; `/web off` stops it.

### Added (stop after client tool calls)

- Dashboard-started Qwen gateways can now stop the model after every completed
  client tool-call batch, independently of memory pressure. The complete call
  list reaches the client before a clean checkpointed shutdown; the next result
  request resumes the same engine session. The option is off by default and is
  available in the Settings window, dashboard command lines and both terminal
  dashboards. Python and C implement and test the same behavior.

### Fixed (pending-tool compaction delay)

- A completed Qwen3.5/3.8 reply that is waiting for client tool results now
  defers its half-context checkpoint when the active engine still has room for
  the result and the maximum reply. Moirai counts the incoming tool-result
  prompt when it arrives; if it still leaves a quarter of the context available
  for the later summary request and output, the live session continues and is
  summarized once after the tool round. A near-full active engine keeps the
  conservative temporary-session fallback. The C chat client now displays the
  compaction phase, part and completion time instead of appearing idle.

### Fixed (oversized client tool calls)

- Qwen3.5/3.8 client-tool errors now distinguish an oversized client call from
  malformed MCP framing. The chat tools advertise the 16 KiB aggregate call
  limit before `edit_file`, and the one-time repair asks the model to continue
  a large edit in smaller, later tool rounds instead of repeating the same
  payload or showing another protocol example. Python and C keep the same
  bounded retry and canonical-record behavior.

### Fixed (literal Qwen parameter delimiters)

- Client-owned Qwen3.5/3.8 tool parameters can now contain an inline
  `</parameter>` in shell commands, source code and other string values. Both
  gateways distinguish the line-delimited framing marker from a literal marker
  inside a value, so commands that inspect or generate Qwen call syntax no
  longer fail with `invalid client tool request: invalid tool call parameter`.

### Fixed (run_command result sits between its boundaries)

- Both chat clients printed the `run_command` result after the flushed
  `[run_command] end` marker, so the output read as `start`, `end`, and only
  then the call and its result (the C client printed the call header after the
  markers too). The result and its call line are now shown between the two
  boundaries, as `start`, result, `end`, in the C and Python clients alike. A
  command that is refused or fails before it runs still shows its call and
  error, without boundaries. `test_chat_c.py` and `test_chat_client.py` now
  pin the ordering.

### Changed (chat overrides and context meter)

- Python and C `moirai-chat` now take an explicit absolute `--home` for
  test/install trees and no longer use `$MYTH_OF_ER_HOME` for their socket.
  Reasoning is gray in color terminals, and
  `--tool-rounds` / `--max-tool-rounds` overrides the client-owned tool-loop cap.
- Both gateways publish real `context_usage` after managed turns. The Ananke
  Activity tab and terminal/TUI show a persistent percentage meter with used and
  limit token counts, including the replacement session after compaction.

### Changed (native half-context checkpoints)

- Discovered Qwen3.5/3.8 configurations now checkpoint a completed native
  managed turn at half of the engine's actual context usage. The live session
  summarizes itself, shuts down cleanly, and leaves an unseeded replacement; the
  next request seeds that session with the rolling summary, recent complete
  messages, instrumentation and exact lexical history recall when client tools
  are in use; relevant excerpts are also refreshed before later user prompts.
  Pending client-tool results are never split across a checkpoint,
  and an unseeded link survives gateway restart without being mistaken for a
  resumable KV cache.

### Changed (OpenAI proxy compaction)

- The interim per-turn compaction opt-out of the Python and C OpenAI proxies is
  lifted: proxy turns now take Moirai compaction (pre-turn, and the post-turn
  checkpoints on Qwen3.5/3.8) as native managed turns do, and the suite's
  opt-out pins were replaced by tests that the proxies compact.

### Fixed (quoted Qwen tool parameters)

- Qwen client-owned tool calls now accept one JSON-quoted value layer when the
  inner value matches a declared non-string type. For example, a `"180"` Bash
  timeout is emitted to Continue as the number `180`, and `"true"`, array and
  object values behave the same way. Both C and Python retain strict failures
  for values that still do not match the schema, and identify the parameter in
  the error without exposing its content.

### Added (OpenAI client prefix truncation)

- Stateless managed proxy requests now survive clients such as Continue that
  truncate the beginning of a replayed transcript. After an exact miss, the
  Python and C proxies compare a strict suffix of canonical user-message hashes
  in private `proxy-mapping.json.users`-style sidecar files. A unique
  same-model match continues the native conversation with only the newest input
  and `expect_messages`; ambiguous, equal-length and tool-result cases retain
  the existing replay fallback. Raw prompts are not stored.

### Changed (live dashboard model activity)

- Both gateways now publish the first available reasoning chunk immediately and
  flush later thinking every 100 ms or 2,000 bytes. Validated client-owned tool
  calls are emitted on the same native event stream and labeled
  `owner: "client"`; the dashboard follows them over its existing UDS connection
  without polling conversation files.

### Fixed (OpenAI slash commands stay local)

- The Python and C proxies now return HTTP 400 `unknown_command` for a
  printable ASCII slash-prefixed newest user prompt before resolving a model,
  mapping a transcript or connecting to the gateway. Older history and trailing
  tool results remain normal inputs.

### Changed (the C runtimes use processes, not threads)

- `moirai` and `moirai-proxy` are now multicall supervisors. Each accepted
  Unix/HTTP connection runs in a `posix_spawn` worker; the gateway's state
  worker is the sole owner of model and conversation state. Queue counters,
  events, approvals and proxy transcript mapping use private file-backed shared
  memory, so worker crashes cannot strand in-process locks.

### Fixed (bounded gateway shutdown)

- SIGTERM now interrupts an active C-gateway reply stream, and frontend or
  shutdown helpers receive a three-second bounded teardown window before they
  are terminated and reaped. A long in-flight generation therefore cannot hold
  the dashboard's Stop operation indefinitely.

### Changed (SQLite is vendored)

- The C gateway now builds with the checked-in SQLite amalgamation in
  `third_party/sqlite` instead of linking the host `libsqlite3`. Gateway and
  native-history test builds use the same source, so the installed binary no
  longer depends on the macOS SQLite shared library or development headers.

### Fixed (test-process and proxy-state cleanup)

- `fake_moirae.py` backend/output fixtures now exit when their gateway or test
  owner disappears, including adoption-by-PID-1 before initialization. The
  orphan regression is in `tests/test_maintenance.py`, and `make test` ends with
  an argv-exact leak check for this checkout's two long-lived fixture roles.
- The C proxy's `--state off` now retains its in-memory managed transcript
  mapping while omitting `proxy-mapping.json`, matching the Python reference.
  Managed continuations still work until that proxy process exits.

### Fixed (Qwen client tool batches)

- Qwen client-owned requests now accept up to eight calls in one reply while
  gateway-owned MCP orchestration retains its four-call limit. Both gateways
  validate the whole batch before committing the canonical reply or engine
  link, and malformed/incomplete client output is HTTP 422
  `invalid_tool_output` rather than a retryable 502. Regression coverage
  checks eight calls, a rejected ninth call, streaming error metadata and
  rollback in both gateways.
- A malformed client-owned call now gets one format-correction attempt in a
  bounded engine rollback before a canonical-replay fallback. Qwen and Muse
  reuse an in-process pre-turn checkpoint and truncate the rejected
  prompt/output tail, while engines without that checkpoint retain the
  fresh-session behavior. Muse snapshots its sliding-attention rings and
  preserves the durable checkpoint at the restored boundary.
  Repeated failure still returns HTTP 422; neither malformed output nor the
  prompt-only correction enters canonical history.
- Both chat clients now flush reasoning while it is generated, and
  `run_command` writes stdout/stderr to the terminal as it arrives rather than
  waiting for command exit. The final status and end marker remain separate.

### Added (the installed terminal client has a C99 runtime)

- **`build/moirai-chat` / installed `moirai-chat`** now provides native socket
  model/conversation listing, streamed chat, reasoning, resume/last/history,
  titles, model selection and clean release without Python. The Python
  reference remains available via `make install-client-python`;
  `tests/test_chat_c.py` covers the C client against both gateway implementations.
- **The C terminal client's workspace tool phase is now native.**
  `read_file`, `search`, `memory_status`, `edit_file` and `run_command` execute on the client
  machine, with descriptor-relative/symlink-confined files, atomic edits,
  bounded output/timeouts, terminal or gateway approval, and suspend-before-run
  support. `--approvals both` races terminal and dashboard decisions through
  the gateway; approval text is escape-safe and edits show a bounded diff.
  Tool calls continue through native `tool_results` without Python.

### Added (the installed proxy has a C99 runtime)

- **`build/moirai-proxy` / installed `moirai-proxy`** serves the native C
  gateway's OpenAI compatibility layer without Python. This MVP implements
  `/health`, `/ready`, `/v1/models`, non-streaming and SSE chat completions,
  explicit managed conversations, the persisted stateless managed transcript
  mapping, unmanaged fallback, client tools, bearer-token/origin checks and
  config/CLI precedence. The Python proxy remains the reference and can be
  installed with `make install-proxy-python`. `tests/test_proxy_c.py` and the
  shared `tests/test_proxy.py` suite check the C runtime against both gateways.

### Changed (the OpenAI proxy uses port 8888 by default)

- The proxy's fallback port is now **8888**, including the dashboard's absent
  `[proxy] port` setting, the example configuration and client-facing
  instructions. A saved explicit port, including 8080, is still honored.

### Removed (the gateways have no OpenAI/HTTP endpoints)

- **Both gateways serve the native protocol on a Unix socket and nothing else.** The TCP listener, `/v1/*`, `/health`,
  `/ready`, `/v1/moirai/*`, the bearer token, CORS and origin checks, `--host` and `--port` are gone from `moirai/server.py`
  and `src/main.c` (`moirai --socket PATH`, or the configured/default socket when the option is omitted; the socket is always on).
  The OpenAI proxy (`moirai.proxy`, `moirai-proxy`) is the
  only network listener: `host`, `port`, `allowed_origins` and `auth_token_env` in a configuration are its keys now, and the
  gateway no longer validates them. The OpenAI message and tool helpers moved to `moirai/messages.py`. A native error carries
  its message without the old `bad request: ` prefix. `moirai-chat` is socket-only (`--url`, `--token-env` and `$MOIRAI_URL`
  are gone; with no socket it says so). Tests drive the gateways through `GatewayFixture` (native operations, and the proxy
  for OpenAI shapes).
- **The dashboard** starts the proxy beside the gateway by default, on port 8888 (a saved `0` turns it off); it no longer
  asks for a gateway port and follows a gateway by its socket only.

### Added (one home for the whole suite)

- **`MYTH_OF_ER_HOME`**, an absolute path that stands in for `$HOME` for the suite's trees: without `MOIRAE_PATH`,
  `MOIRAI_PATH` or `ANANKE_HOME`, they are `$MYTH_OF_ER_HOME/.moirae`, `.moirai` and `.ananke`, and `~/.moirae`, `~/.moirai`
  and `~/.ananke` in a configuration mean the same places. Both gateways (`moirai/paths.py`, `src/suite_path.h`), the engines
  (`moirae/include/moirae_paths.h`), the dashboard (its default installation, process attribution and files), the installer
  and the Makefiles (`make install`, `make install-app`) read it, so that QUICKSTART.md can be rehearsed in one directory on
  the machine and the account in use. A relative value is an error. `tests/test_paths.py`, `tests/test_parity.py` (both
  gateways), `ananke/tests/test_dashboard_suite.py`, `moirae/tests/test_qwen_session.c`.

### Changed (the Qwen3.8 engine bounds its cache file on disk)

- **`moirae_kv_release_tail`**: at each checkpoint and when it resumes, the Qwen3.8 backend punches out the part of the cache
  file that lies beyond the checkpoint's positions when it takes more than 256 MiB more disk than they need, and says so.
  A live run once found caches of 8 to 16 GiB for 22,000 tokens (1.3 GiB when sparse) that pushed the others out of the 32 GiB
  limit; not reproduced since, see root `TODO.md` item 13. `make test_kv_cache_limit`; `make test_qwen3_5_checkpoint`.

### Added (the dashboard starts and stops the proxy beside the gateway)

- **`ananke_dash.py start` starts `moirai-proxy` beside the gateway** when the installation has a saved proxy port
  (`proxy NAME PORT|off`; the window's switch and port; `w` in the terminal) or `--proxy-port N` is given, in front of the
  gateway's native socket, with its own log; `stop` (the window's Stop, `h`) stops it first. The installed launcher now
  runs a script (`lib/moirai-proxy/moirai_proxy_main.py`), so that the process's command line says what it is and the
  dashboard lists it (`proxies`, kind `proxy` in the process tree). Tests: `ananke/tests/test_dashboard_gateway.py`
  (`ProxyTest`, `KindTest`); run live against Qwen3.8-27B.

### Added (the proxy is installed)

- **`moirai-proxy`**: `make install` (and `make install-proxy`) puts a launcher in `$MOIRAI_PATH/bin` and the proxy's two
  sources under `lib/moirai-proxy`, as it does for `moirai-chat`; `make uninstall` removes them. A port in use is said, with
  what to do, and not a traceback. `tests/test_proxy.py` (`InstalledProxyTests`: from any directory, through a link,
  not shadowed by a directory of the user's).

### Added (the proxy keeps its chats across a restart)

- **`moirai.proxy` writes its fingerprints, and the conversation it left open, to `proxy-mapping.json`** beside the
  gateway's socket (`--state FILE|off`, config key `state`; private, written whole and renamed at every change, hashes and
  IDs only). A restarted proxy continues its chats in their conversations instead of seeding new ones, and releases the
  one it left open; a missing, damaged or stale file costs a seed, as an unknown transcript does. `tests/test_proxy.py`
  (`StatelessTests`, both gateways).

### Fixed (the C gateway resumes the engine session of a released conversation)

- **A conversation that was released, or whose gateway was restarted, goes on in the engine session it had**, as the
  Python gateway's does, so that a return costs the engine's start and the rest of a checkpoint (1.6 to 3.8 s for a
  22,000-token Qwen3.8 conversation, against about 50 s for the replay it was). The link was written but never matched:
  `matching_engine` compared the stored identity in its key-sorted form with the unsorted one it built, so no link ever
  matched, and every return rendered the whole record into a new engine session (and left the old one on disk).
  Also: the record keeps its links while a turn is written (a replaced session is removed when the next link is
  written, not leaked); a turn that failed in the engine forgets the links and removes the sessions (the engine took
  part of a turn the record lacks); a gateway that is stopped releases the open conversation first, so that its
  restart resumes; a resume that fails (the session directory is gone, a crash left its sockets) is a replay into a new
  session and not an error. `MOIRAI_DEBUG_RESUME=1` says why a link was not used. `tests/test_switch.py`
  (both gateways; the fake engine fails its Nth reply with `FAKE_MOIRAE_FAIL_NTH`).

### Changed (clients on the native socket)

- **`moirai-chat` talks to the gateway's native socket** (`moirai/native_client.py`, over `moirai/native_wire.py`, which the
  proxy shares): `--socket PATH`, `$MOIRAI_SOCKET`, else the default socket when it exists. The same chat code runs on both:
  replies, tool calls,
  approvals (the one connection of an `approval.request` is polled), events and the release/suspend/title calls.
  `make install-client` installs the two new modules. The later endpoint-removal entry above makes this socket-only:
  `--url`, `--token-env`, and `$MOIRAI_URL` no longer exist. `tests/test_chat_client.py` runs the native client against
  both gateways; `tests/test_dashboard_socket.py` runs the dashboard's code against both.

### Added (stateless requests onto managed conversations)

- **`moirai.proxy --stateless managed`, now the default** (config key `stateless`; `unmanaged` keeps one plain turn per
  request; run against real Qwen3.8-27B first, see ROADMAP Phase 17): a request that replays its transcript continues the managed conversation whose earlier messages it matches
  (fingerprinted by model and message, tolerant of a reply's reasoning and blank space; sent as the new tail with
  `expect_messages`), else starts a conversation seeded with the transcript, else runs unmanaged; the proxy releases the
  conversation it left open before using another, and a chat waits up to 30 s for another chat's reply (then `503`). A turn that
  fails right after `started` is now a real HTTP status for a streamed request too. `tests/test_proxy.py` (`StatelessTests`;
  `TEST_PROXY_STATELESS=managed` runs the other proxy tests that way).
- **Fixed in the C gateway:** a native `turn` refused because another conversation is open is `conversation_busy`, as in the
  Python gateway (it was `conflict`); `tests/native/managed_conversation.json` holds the case.

### Added (native socket in the C gateway)

- **`src/native.c`, the native protocol of `NATIVE_PROTOCOL.md` in the C gateway** (`--socket PATH`, config key `socket`):
  lock file, stale-socket replacement, mode 0600, peer-uid check, a thread per connection, the unary operations, events,
  approvals, and `turn` (unmanaged or managed, history seed, `expect_messages`, client tools, reasoning split, typed events,
  errors with codes). `handle_chat` accepts a native history seed and `moirai_expect_messages` (409 `conflict`), and
  the coordinator counts `disconnects_drained`. Both gateways run the same recorded exchanges
  (`tests/native/*.json`, `tests/test_native_recorded.py`); the proxy tests run against either (`TEST_PROXY_GATEWAY`).

### Added (OpenAI proxy)

- **`moirai/proxy.py`, an OpenAI-compatible proxy in front of the native socket**: chat completions (streamed or not, the
  client's tools, pictures, `moirai_session_id`), models, health and readiness, the bearer token, allowed origins and CORS.
  Every request was initially one unmanaged native turn. It imports nothing from the gateway. `tests/test_proxy.py`;
  `GatewayFixture` later made the proxy the OpenAI side of gateway tests (there is no longer a `proxy` gateway
  implementation). The native `turn` takes tool results as the input of an unmanaged
  turn, as a plain request does.

### Added (native protocol, Python gateway)

- **The gateway's own protocol on a Unix socket** (`--socket PATH`, or `socket` in the configuration; opt-in when first added),
  as designed in `NATIVE_PROTOCOL.md`: length-prefixed JSON frames, one exchange per connection, `turn` (managed or
  unmanaged, with typed `reasoning`, `text`, `tool_call`, `warning` and `progress` events, a `history` seed for a new
  conversation and a conditional `expect_messages`), conversations, events, approvals as a stream, `hello`, models,
  readiness and metrics. The socket has mode 0600 in a private directory, one gateway holds it, and a peer of another
  user is closed. Python gateway only (`moirai/native.py`); `tests/test_native.py`. The coordinator gained
  `expect_messages` (`ConflictError`) and `conversation_length`.

### Fixed

- **The C gateway refused a turn whose message was over 32 KB when compaction was on** ("compaction could not count the
  tokens of the conversation", HTTP 502). Its pieces for the tokenizer were a few bytes longer than the tokenizer takes.
  A pre-existing bug, found with the 256K build and a 300 KB prompt; `tests/test_compaction_parity.py`.

### Changed (Qwen3.5/3.8 session tools per precision)

- **A Qwen3.5/3.8 precision has its own session tools and frontends**, beside its backend (`bin/qwen3.8-27b/<precision>/`),
  because moirae now compiles a context limit chosen for the precision into all of them. Both gateways' discovery uses
  them, and an older install's shared tools in `bin/qwen3.8-27b/` for a precision that has none of its own.
  `tests/test_registry_parity.py`.

### Added (progress of a compaction)

- **A compaction reports its progress** (both gateways): `compaction_progress` events on `/v1/moirai/events` and SSE
  comments (`: moirai-progress {...}`) on the streamed response, with the phase (`summarizing`, `starting`, `reading`,
  `done`, `failed`), the run being summarized, the pieces of the summary written and the seconds taken. `moirai-chat`
  prints it, and the dashboard's terminal view lists the compactions that go on. `tests/test_compaction_parity.py`.

### Added (a live session summarizes itself)

- **`summary_in_session`** (both gateways, on in the Qwen default): a compaction asks the live Qwen session, which holds
  the conversation in its KV cache, to summarize it, instead of reading the older messages again in temporary sessions.
  A session that is not running or is full, a model that answers with a tool call, or a failed reply falls back to the
  runs. `tests/test_compaction_parity.py`.

### Added (compaction on by default for Qwen)

- **A Qwen3.5/3.8 model discovered with its `tokenizer.json` and `qwen_vocab_aot.bin` installed gets compaction** for
  its managed conversations (both gateways, `--discover` and the dashboard's gateway start). A conversation that outgrew
  the engine's context used to end there: every later request was refused. The context is the limit the engine was
  built with, so a 64K and a 256K build both work.
- **`context_tokens` is optional**: left out, the limit comes from the engine's session metadata. **`summary_chunk_chars`**
  sets how much of the conversation one summary request takes (capped to what fits the context), so a long prefix is
  summarized in few requests. **`managed_only`** leaves requests that are not managed conversations alone. Parity tests
  in `tests/test_compaction_parity.py`, `tests/test_registry_parity.py`.

### Added (approvals relayed through the gateway)

- **`/v1/moirai/approvals`** in both gateways: a client that runs the model's tools asks whether a command or an edit may
  run, and the dashboard (or anything that reaches the gateway) answers approve, deny, or approve-and-suspend; the first
  answer wins; the events stream carries the question and the answer. `tests/test_approvals.py`.
- **`moirai-chat --approvals terminal|gateway|both`** (default `terminal`: a client opts in to answers from the gateway).
  With `both` the terminal and the dashboard can each answer; with `gateway` a client without a terminal is driven from
  the dashboard.

### Changed (tool results in managed conversations)

- **A managed conversation takes tool results only for the calls of the reply it ends with, all of them.** Results for a
  conversation that is not waiting for any, or too few or too many, are HTTP 409 and change nothing (a refused request
  leaves the idle suspend watching); results in a `new` conversation are HTTP 400. Both gateways, for every model.
- **The conversation's own system text opens the tools turn of a managed Granite-H or RWKV-7 conversation**, before the
  tools; it was left out.

### Added (the client's tools in managed Granite-H and RWKV-7 conversations)

- **A managed Granite-H or RWKV-7 conversation takes the client's `tools`** and the results of its call, in both gateways,
  and keeps them as `tool_calls` and `tool` messages next to `user` and `assistant`, so the record can be replayed into a
  new engine session (after a release, a changed tool set or a suspend that could not resume), and the conversation can be
  suspended and resumed like a Qwen one. `moirai-chat --workspace` offers the tools to these models too.
  `tests/test_managed_client_tools.py` (both gateways, and byte-for-byte equal engine input) and
  `tests/test_client_tool_framing.py`.
- **Fixed:** a stateless Granite-H or RWKV-7 request with client tools crashed the Python gateway when a plain user
  message followed a tool round; it is sent as a plain message, as the C gateway did. Tool results without the tools of
  the request are refused for a managed conversation in both gateways (the Python gateway took them as a user message).

### Added (idle suspend from the dashboard)

- **The ananke dashboard sets `client_tool_idle_seconds`** for the Qwen models of the configuration it writes at a start
  (window: Settings tab, Gateway box; terminal: `z`; command line: `idle-suspend NAME SECONDS|off`; default off). Other
  models are left alone, since a `pressure_suspend` on Granite would switch on its tool suspend.

### Removed

- **`.github/workflows/ci.yml` and `live.yml`.** There are no GitHub Actions workflows for now; the `make ci-fast`,
  `make ci-sanitize`, `make live` and `make fuzz` targets they ran remain, and commit `f5a5398` has the workflow files
  to bring back when another developer joins.

### Added (the chat client as an installed command)

- **`moirai-chat`**: `make install` installs the chat client as a command in `~/.moirai/bin` (a shell launcher and the two
  Python files under `lib/moirai-chat`), so it runs from any directory, also through a symbolic link, with the Mac's own
  Python 3. `make install-client` installs only it. `InstalledLauncherTests` in `tests/test_chat_client.py`.

### Added (the model decides to be suspended)

- **The user can choose it too:** at a `run_command` approval prompt `s` approves the command and has the gateway stop the
  model while it runs, regardless of the model's request, the memory level or the command's length.
- **`POST /v1/moirai/sessions/<id>/suspend`** in both gateways: stops the engine of a conversation that waits for the
  client's tool results (Moirae's safe shutdown); the next request starts it again. `GET /v1/moirai/session` now reports
  `memory` in the C gateway too.
- **`moirai.chat --workspace`**: a `memory_status` tool (the gateway machine's free memory) and a `suspend` argument of
  `run_command`; `--suspend auto|ask|never` decides whether the client honors it (auto: under memory pressure and for a
  command of at least 30 s). The model is told the outcome in the command's result.

### Added (suspend a conversation that waits for the client's tools)

- **`pressure_suspend.client_tool_idle_seconds`**: a managed Qwen conversation whose last reply called the client's tools
  and has had no results for that long has its engine stopped when memory is under pressure, and started again in the
  same engine session (Moirae's safe shutdown; the engine rebuilds its state from the saved token history) by the next
  request or wake-up. `/ready` reports `suspended`; an event says so. Both gateways;
  `ClientToolTests` in `tests/test_qwen_tools.py`. (The `MOIRAI_LIFECYCLE_FORCE_PRESSURE` test hook, `1` or `0`, is
  honored by the Python gateway too now, and the C gateway no longer suspends when `memory_pressure` cannot be read.)

### Added (client-owned tools in managed conversations, and coding tools in the chat client)

- **A managed Qwen conversation takes the client's `tools`** and the results of its calls (`tool` messages), in both
  gateways, so a client on another machine, or of another user, runs the tools while the gateway keeps the conversation.
  The record has `tool_calls` and `tool` messages next to `user` and `assistant`; other tools, or a resume, replay it.
- **`moirai.chat --workspace DIR`** gives the model `read_file`, `search`, `edit_file` and `run_command`, run in `DIR` on
  the client (`moirai/client_tools.py`): files are confined to `DIR`, edits and commands need approval (`--yes`,
  `--read-only`). `tests/test_client_tools.py`, and `ToolTests` in `tests/test_chat_client.py` against both gateways.

### Added (a chat client for a running gateway)

- **`python -m moirai.chat`**: a stateful HTTP client for managed conversations (new, `--list`, `--last`, `--resume`),
  with history on resume, a streamed reply with the reasoning split from the answer, the tool calls of the turn, wake-ups
  delivered into the conversation, and commands (`/help`). Standard library only, so it works against a remote gateway.
- **`GET /v1/moirai/conversations[?limit=N]` and `/v1/moirai/conversations/<ID>`** in both gateways, for a client that
  cannot read the ownership root. A request with an `Origin` header is refused unless the origin is allowed.
  `tests/test_conversations_api.py` and `tests/test_chat_client.py` run against both gateways.

### Fixed (found with the chat client)

- **C gateway: no CORS headers were sent.** `CORS` was a pointer, so `buf_puts` (which takes the length of a literal from
  `sizeof`) wrote only its first 7 bytes, `Access-`, and every response lost its `Access-Control-*` headers; a
  streaming response's `X-Moirai-Session-Id` header became `Access-X-Moirai-Session-Id`. The headers are whole now and
  `Access-Control-Allow-Headers` names `Authorization`, as Python's does.
- **C gateway: a managed turn that used a tool recorded the wrong assistant message** (Granite: empty; Qwen: the words
  before the call), so the conversation's history, replay and search index lacked the answer. It records the answer that
  follows the tool's result, as the Python gateway does (`RecordTests` in `tests/test_qwen_tools.py`).

### Added (history search for Qwen3.8 / Qwen3.5)

- **`history_memory` for the `qwen3_5` template** in both gateways: a managed conversation offers the model
  `history_semantic_search` in its own tool list, beside any MCP tools; a call is read in the model's format, runs on the
  conversation's index (MiniLM), and its result, marked as data, goes back with the other results of the reply. Three
  searches a turn; a failed search shows the model its error. Ordinary requests are neither offered the tool nor refused.
  No evidence model for Qwen (`evidence_*` is refused). `history_memory` is now a capability of Qwen models.
- `--discover` (both gateways) writes `history_memory` for Qwen models when MiniLM's program, Metal library, weights and
  tokenizer are installed. `tests/test_qwen_tools.py` (`HistorySearchTests`) and `tests/test_registry_parity.py` check
  both gateways; `MOIRAI_LIFECYCLE_FAKE_HISTORY` now gives the Python gateway the fixed fake result the C one had.

### Fixed

- C gateway: a managed conversation (`moirai_session_id`) started while an ordinary request's session was live
  reused that session, so the new conversation carried the other client's history in its record and in the model's
  context. The ordinary session is now ended first (the Python gateway refuses with HTTP 409). Found with Continue CLI
  and a managed request on the same gateway; `test_a_managed_conversation_does_not_inherit_an_ordinary_sessions_history`.

### Added (installed chat-template catalog)

- The C gateway looks for the chat-template catalog in `$ANANKE_CHAT_TEMPLATES`, then in `<prefix>/share/chat_templates.json`
  beside the installed `<prefix>/bin/moirai` (which the root `make install` writes), then, as before, in
  `../ananke/chat_templates.json` from the directory it runs in. An installed gateway no longer fails with
  `invalid chat_template` when it is started from another directory.

### Added (Qwen3.8 / Qwen3.5 tool calling)

- **MCP orchestration for the `qwen3_5` template** in both gateways: the model's own `# Tools` system turn, strict
  `<function=...><parameter=...>` call parsing with schema-typed values, up to four calls per reply, results in one
  `<tool_response>` turn, and `tool_call` / `tool_result` events as for the other models. The tool-call markers are sent as
  control tokens. Built-in MCP (`MOIRAI_BUILTIN_MCP`) now covers these models too. Checked live on Qwen3.8-27B
  Q4_K_M with the clock tool (`tests/test_qwen_tools.py`, `src/qwen_tools.c`).
- **Client-owned `tools` for Qwen** (`client_tools` capability) in both gateways: the model's calls (several per reply)
  are returned as `tool_calls` after the words that came before them, and the request's history, with its earlier
  calls and `tool` results, is rendered by the model's own template. A live session continues with just the new
  turn when the history matches (same tools and effort, the reply as sent, one user message or the results of the
  last reply's calls); otherwise the whole history is rendered into a new one. Streamed calls carry an `index` (every model's,
  as OpenAI's format has it). Verified live on Qwen3.8-27B Q4_K_M, where two parallel calls and their results
  took 38 prompt tokens in the second request.
- Fixed: both gateways dropped `</think>` and `<think>` from the reply they remembered (and, for the Python one, from a
  Qwen conversation's record), so a later request that echoed the reply never matched the live session, and a record with
  the marker was refused for replay. The C gateway's remembered reply also held the space between calls.
- Fixed: in the C gateway, a user message starting with `{` was taken for a tool result on a live Qwen conversation with tools.

### Added (wake-ups and timers in the C gateway)

- **The C gateway runs wake-ups** (`src/wakeups.c`), so `moirai-timers` works with both gateways: the `wakeups`
  section (same keys, defaults and checks as the Python gateway's), a scheduler thread that reads the same schedule
  file under the same lock, the same message, limits (daily limit, retry, grace) and `wakeup` / `wakeup_failed` events
  on `GET /v1/moirai/events`, and the calling conversation, model and limits passed to the timers server in its
  environment (`MOIRAI_WAKE_*`). A wake-up's turn is the chat request a client would make, with its response captured
  instead of written, so tools, the conversation record and tool-call events are an ordinary turn's. It waits while a
  request runs or another session is active. `MOIRAI_BUILTIN_MCP=timers` no longer stops the C gateway, and
  `--print-config` gives the same configuration from both. `tests/test_wakeups.py` runs every gateway scenario
  against both gateways, plus `--check-config` of good and bad `wakeups` sections.
  One difference: an engine that fails to start for a wake-up leaves the entry `fired` in the C gateway (the turn had
  been admitted) where the Python gateway drops it; either way it is not run again and an event says why.

### Added (tool calls on the event stream)

- **`tool_call` and `tool_result` events** on `GET /v1/moirai/events` in both gateways, for every MCP tool call and
  history search (`call` pairs them; `arguments` and `result` are cut to 2,000 bytes). The Python gateway always
  has the stream now (it needed `wakeups` before); the C gateway gains the endpoint (`src/events.c`: a 256-event
  ring, `?conversation=` filtering, a keepalive every 15 s). `tests/test_tool_events.py`.

### Added (settings from the ananke dashboard)

- **`MOIRAI_DEFAULT_SYSTEM_FILE`**: the file's text opens every new managed conversation that has no system message,
  replacing the catalog's default; it is copied into the conversation and read for each new one. In both gateways
  (`moirai/settings.py`, `src/settings.c`; the C gateway now writes it into its conversation record too).
- **`MOIRAI_BUILTIN_MCP`**: the built-in MCP servers that are on (`clock`, `timers`, `reflection`), applied to the
  configuration at load: servers added or removed, their tools added to or removed from every model that can
  orchestrate, `wakeups` for `timers`; `--print-config` in
  both gateways prints the result. `tests/test_settings.py`, `tests/test_settings_parity.py` and
  `DefaultSystemTests` / `DashboardEditTests` in `tests/test_gateway.py` (run against both gateways) cover them.
- `tests/test_gateway.py`'s `GatewayHarness` holds what `GatewayTests` shared with the new test classes.

### Added (`make install` for Moirai)

- **`make install` and `make uninstall`** copy the built `moirai`, `moirai-reflection`, `moirai-timers` and
  `moirai-clock` to `$PREFIX/bin`; `PREFIX` is `$MOIRAI_PATH` when set (an absolute path; empty means the default),
  else `~/.moirai`, like Moirae's install with `MOIRAE_PATH`. It never builds, and refuses a relative prefix or a
  program that is not built.

### Added (Qwen3.5-27B)

- **The `qwen3.5-27b` chat template** in both gateways (`ananke/chat_templates.json`, `"reasoning_effort": false,
  "preserve_thinking": false`): Qwen3.8's renderer without the reasoning-effort line, and with the reasoning of an
  earlier reply kept only after the last user message, as the official template does (compared with it in
  `tests/test_chat_template_oracle.py`, and between the gateways in `tests/test_parity.py`). `reasoning_effort` is
  validated and ignored for it. The model registry lists `qwen3.5-27b-<precision>` (43 models in all). The engine runs
  it unchanged: all seven oracle cases match Hugging Face, and a live request through each gateway (a follow-up in the
  live session, a video) answers correctly.
- `make test` also runs `tests/test_model_registry.py` (its capabilities test had not known `vision`) and
  `tests/test_chat_template_oracle.py`.

### Added (Qwen3.8-27B reads videos through the gateways)

- **`video_url` content parts in user messages** (base64 `data:video/...` URLs holding an MP4 or QuickTime movie; 20 MiB
  each, 2 per request, 16 pictures and videos together) for models with `vision`, in both gateways, with the same
  messages. A video's marker is a picture's with the name `v` + 31 hex digits (`images.is_video_name`), so a
  video's cost is known from it: the window is charged 8,192 tokens a video (a typical clip; the gateway does not
  decode it), and summaries and searches see "[video]". The engine samples and reads it (2 frames a second, the time
  before each pair of frames, as Hugging Face's processor does); see `ananke/docs/PROTOCOL.md`. Checked live with the
  Q4_K_M model through both gateways: it follows a coloured square across a clip and says when.
- `does not take pictures` is now `does not take pictures or videos`, and a request may hold at most 16 pictures and
  videos (the message names both).

### Added (timers, alarms and a clock: a model wakes itself; Python gateway)

- **`moirai-timers`** (`src/timers_mcp.c`) is a stdio MCP server with the tools `timer` and `alarm`: a model arms
  a wake-up with a note for itself (1 second to 7 days ahead), lists and cancels it. One pending wake-up per
  conversation, none while answering one, a configurable limit in 24 hours (`MOIRAI_WAKE_MAX_PER_DAY`, default 20).
  **`moirai-clock`** (`src/clock_mcp.c`) is a read-only `clock` tool: the time in any IANA zone, and conversions.
- **The gateway wakes the conversation.** A `wakeups` section makes the Python gateway run a scheduler thread that
  adds the note to the conversation as a clearly marked message when a wake-up is due and runs a turn; the reply is
  kept in the conversation and published on the new `GET /v1/moirai/events` stream. Delivery is at most once;
  a wake-up waits while a request runs or another conversation is active, and is dropped, with an event, after
  `grace_seconds`. The gateway passes the calling conversation, its model and the limits to the server in its
  environment (`mcp_orchestration.call(..., extra_env)`); `Coordinator.admission` can refuse at once (`immediate`).
  The C gateway has them too now (see below).

### Added (Qwen3.8-27B reads pictures through the gateways)

- **`image_url` content parts in user messages** (base64 `data:image/...` URLs only; PNG, JPEG, GIF, WebP, BMP, TIFF;
  16 MiB each, 16 per request) for models with the new `vision` capability, in both gateways. The request body
  limit is now 32 MiB (was 1 MiB). The bytes live in a bounded in-memory store under their SHA-256 (`moirai/images.py`,
  `src/images.c`); messages and conversation records hold a marker (U+E002, 32 hex digits, U+E003), which text from a
  client or a reply can never make. The prompt carries the picture as `FS name SUB`; the gateway leaves the file in
  `<session>/images/incoming/<name>` first. Summaries and history searches see "[picture]", and the window is
  charged 1,282 tokens a picture. Pictures in other roles, for a model without `vision`, malformed or too many are
  HTTP 400 with the same message in both. The C gateway now also rejects content parts that are not text or
  pictures (it used to drop them), as the Python gateway did.

### Added (`MOIRAE_PATH` and `MOIRAI_PATH`: move the trees for debugging, sandboxing and tests)

- **`MOIRAI_PATH` (default `~/.moirai`) and `MOIRAE_PATH` (default `~/.moirae`) set where the gateways keep
  their files.** The default `ownership_root` is `$MOIRAI_PATH/session` and the default `session_root`
  `$MOIRAE_PATH/session`; `--discover` and `--list-models` look under `$MOIRAE_PATH` (a generated
  configuration keeps `~/.moirae` with its tilde when the variable is unset). An explicit `session_root`
  or `ownership_root` in the configuration still wins. The Python (`moirai/paths.py`) and C gateways read
  them alike, and the engines they start inherit them. A value that is not absolute is a configuration
  error and is never replaced by the real tree; an empty one is the default. The C gateway now also
  creates the missing parents of its ownership root, as the Python gateway did. The Python
  `config validate` used `~/.moirae/session` as the default `ownership_root` too, and now checks the
  right one.
- **`MOIRAE_TMP` (default `/tmp`) moves the backends' KV-cache file** (`moirae-kv-<session>-<random>`, gigabytes),
  the one scratch file that was outside both trees. Moirai needs no such variable: its atomic-write temporaries
  sit next to their targets and the rest follow `TMPDIR`. `make models_all` now includes the Qwen3.8 engine,
  which it had left out.

### Added (Qwen3.8-27B in the gateways: thinking, effort and compaction)

- **A request chooses whether Qwen3.8 thinks and how hard.** `enable_thinking` and `reasoning_effort`
  (`xhigh`, `medium`, `low`), at the top level or in `chat_template_kwargs`, change the rendered prompt as
  the model's own chat template does (checked against its Jinja template for every combination). A bad
  value is a 400; models without the new `reasoning_control` capability, reported by `GET /v1/models` in
  both gateways, ignore them. The Python and C gateways render identically (`tests/test_parity.py`).
- **A later turn goes to the live session as a continuation.** The engine's frontend wraps every message in
  the whole template, system turn included, which is wrong after the first turn of Qwen3.8's history (it ends
  with the reply as written, with no end-of-turn token). The gateways now send the closing `<|im_end|>`, the
  user turn and the generation prompt as a raw message (`continuation_segments`), which is also how the
  thinking choice reaches a session already running. A different effort, which lives in the system turn,
  starts a new session; a managed conversation keeps its first turn's effort.
- **Qwen3.8 compacts.** `qwen3_5` is a compaction (and replay) style in both gateways. Its summary request
  is rendered with thinking off, so the summary is the reply and not its reasoning, and a conversation whose
  replies hold `<think>` markers can be resumed (the Python gateway rejected any reply with control tokens).

### Changed (the Python gateway no longer rehashes the embedding models' files)

- The native MiniLM and evidence (TinyRoBERTa) adapters hashed their weights, executable and model
  directory every time one was built and again on every `check_model()`: about 450 MB for one MiniLM
  search, and a pass over the 312 MB TinyRoBERTa weights for each verification. `moirai/filehash.py` now
  remembers each hash against the file's stat key (device, inode, size, mtime, ctime) as `src/history.c`
  does, and never trusts a file modified within two seconds. After the first use the same search hashes
  nothing, and the first use reads the MiniLM weights once instead of three times. The values are
  unchanged, so existing vector indexes stay valid. Message, conversation and compaction digests stay
  content hashes: they are not of files, and the two gateways exchange them.

### Added (carrying a conversation to another model: `transfer` and `retrieval`)

- **A summary loses details, so a model that takes over a long conversation can also be given the
  original messages that match its question.** `compaction` (and the new `transfer`) take a
  `retrieval` option: when an engine session is seeded from a summary (after compacting, or on a
  switch), the earlier messages that bear on the latest question, found by meaning (MiniLM over
  sentence-sized chunks), by words (BM25) or both, are added to the summary's system message as they
  were said. `moirai/retrieval.py` holds the search; a failure costs the excerpts and not the turn.
  The measurements are in `benchmarks/README.md` (`tests/e2e_recall_transfer.py`,
  `tests/e2e_switch_transfer.py`).
- **Mamba-Codestral and RWKV-7 can be moved to and from.** They are in `REPLAY_STYLES`, so a
  conversation replays into and out of them. Their live sessions are still never compacted: they take
  `transfer` (the fields of `compaction`), which is used only when a fresh session is seeded. A model has
  `compaction` or `transfer`, not both. Python gateway only.
- A fork now carries the summary with the messages it copies (it is valid for the same messages), and a
  summary whose engine session is not linked to the conversation counts as made by another model, so
  the whole conversation is replayed when it fits.
- **The C gateway does retrieval too** (`src/retrieval.c`, `history_semantic` in `src/history.c`): the same
  sentence chunks, BM25 and fusion, with excerpts for a session seeded from a summary and, with
  `per_turn`, for each question of a live one. `provider: "python"` is refused at startup. A parity test
  (lexical, with the fake engine) and `tests/e2e_retrieval_parity.py` (real MiniLM, 48 questions, no
  differences) hold it to the Python output. The only known divergence is that BM25 lowercases ASCII
  only.
- **`retrieval.per_turn`** gives a live session that holds the rolling summary the earlier messages that
  match each new message, ahead of the question and not stored.

### Fixed (a summary that hit the generation cap)

- A compaction summary that the engine's 512-token generation cap cut off (ETB) used to fail the
  compaction, so a long conversation could never be summarized. It is now kept up to its last complete
  sentence (both gateways), and the summary prompt asks for at most 250 words. A cut summary with no
  complete sentence still fails (502 in the C gateway). A question longer than 400 characters is cut
  before retrieval embeds it, so it can no longer make every excerpt fail.
### Changed (switching models keeps the conversation, and fits it to the new model)

- **A conversation can move between more kinds of model.** Replay used to need both models to use a
  plain ChatML template. It now works for every style the gateway can render from role and text alone
  and also compact (`REPLAY_STYLES`: `chatml`, `chatml_no_system`, `granite_h`, `devstral`), so a
  conversation can go between Qwen, Kanana, Zamba2, Granite H and Devstral. Conversations with
  model-specific control tokens or tool events are still refused, and Mamba-Codestral and RWKV-7
  (which do not compact) are still not targets.
- **A switch is checked against the new model's context.** When the target has `compaction`
  configured and the conversation already has a summary that was made while it was on another model,
  the whole conversation is replayed if it fits the target (a larger model has the room that made the
  summary necessary elsewhere); if it does not, the target continues from the summary and the messages
  after it, and summarizes the rest itself. The summary is kept either way, because the digest rule
  that decides when it applies is unchanged. A target without `compaction` is not checked, as before.
- Compaction is now available for Devstral in both gateways (`devstral` joins the supported styles of
  the C gateway as well, so that `/v1/models` reports the same capabilities from each).

### Added (Devstral 2 123B)

- **`devstral-2-123b-instruct-2512`** is in both registries (Python `model_registry.py`, C
  `registry.c`) as a Q4_K_M model on the `devstral_*` programs, with a new `devstral` template style:
  `<s>`, the template's default coding-agent system prompt unless the conversation opens with a
  system message (a later one is its own `[SYSTEM_PROMPT]` block), `[INST]…[/INST]` user turns with
  consecutive same-role messages joined by a blank line, `</s>` after assistant turns and
  `[TOOL_RESULTS]` blocks for tool messages. The Python and C renderers agree byte for byte (parity
  test with repeated roles) and match the model's own Jinja template for the default system, repeated
  roles and tool turns. Client tools and MCP orchestration are not offered for it yet (it uses
  Mistral's `[TOOL_CALLS]` form, which the gateways do not parse).

### Fixed (rolling compaction survives a restart)

- **A restarted gateway summarized the whole chat again.** The rolling summary (what it covers, a digest
  of those messages, the text, and the engine session seeded with it) lived only in memory, so after a
  restart the next compaction started over from the first message: it spent a run of summary requests
  on history already summarized, summarized a summary's worth of detail a second time, and could fail
  with 409 "conversation prefix is too large to summarize" for a chat that was fine before. It is now
  saved beside the conversation record (`compaction.json`: private file, written atomically, read with
  `O_NOFOLLOW`, an owner and size check and strict validation) after each compaction and read when a
  managed conversation has no summary in memory. It is used only while the digest of the messages it
  covers still matches, so a stale or foreign file costs a new summary and nothing else; a failure to
  write it is logged and does not fail the turn. `tests/test_compaction_parity.py` restarts a gateway
  mid-chat (Python to Python, C to C, Python to C) and damages the file in five ways.
- **The two gateways computed different digests,** so a summary could never have been shared: Python hashed
  a JSON list, C hashed `role NUL content NUL`. Both now hash each role and content as UTF-8 behind its
  length and a colon (also unambiguous where the C form was not).
- A fake-engine race that made some tests fail with "a Moirae process exited during start-up": the
  fake output frontend and backend both removed a stale `stop` file, and the second one crashed.

### Added (fuzzing)

- **`make fuzz`.** Harnesses in `tests/fuzz/` for the JSON parser (its own output must parse
  back to the same value), the schema validator, the MCP client (a server's replies as a stream,
  through `rpc`, `discover` and the result formatter, which is now `format_call_result`), the
  reflection server (state file contents and requests; the state it saves must load again), and
  the BPE, RWKV (tokens must spell the text) and WordPiece tokenizers. They are libFuzzer harnesses;
  without a libFuzzer runtime a built-in driver mutates seed inputs under ASan and UBSan. Two million
  runs of each found one bug, below.

### Fixed (JSON numbers)

- **The C JSON parser accepted numbers it could not write back.** A number too large for a double
  (`1e9990`) parsed to infinity, and the writers print that as `inf`, which is not JSON: a tool
  argument like it would have been sent to an MCP server as invalid JSON. The parser now follows
  RFC 8259 (no `+1`, `.5`, `1.` or `01`, as in Python) and refuses a number that is not finite.

### Fixed (a call that stops short)

- **A model that began a tool call and stopped made a request fail.** A reply of `Ok.`, then an
  opening `<tool_call>` marker and nothing more, was a 502 ("invalid tool-call framing" in the
  Python gateway, "invalid client tool request" in the C gateway). It is now the model's reply
  (`Ok.`, finish reason `stop`) in both, for client tools, MCP and history search. Words before a
  call that does say something stay a framing error in the Python gateway, as before. The C gateway
  also drops the words before a call from the final answer of a non-streamed request, as Python does.

### Fixed (Granite tool calls)

- **Granite's malformed tool calls were mostly the prompt's doing.** Both gateways showed the call
  format compactly (`<tool_call>{"name":"Read","arguments":{}}</tool_call>`), unlike Granite's chat
  template, which puts the call on lines of its own with spaces in the JSON. With 4-bit weights, 6 of
  36 client-tool requests (17%) ended in a comma-separated list of calls and no `</tool_call>`
  ("invalid client tool request"); in the template's layout 0 of 36 did, and FP16 weights gave 0 of 36
  in either layout. The example is now `<tool_call>`, newline, `{"name": "Read", "arguments": {}}`,
  newline, `</tool_call>`. For the tools the gateway runs itself (MCP, history search) it shows the
  template's own placeholders (`<function-name>`, `<args-json-object>`): a made-up name like
  `server/tool` was copied verbatim and broke every history search. The live Granite evaluation
  (`tests/e2e_granite.py`) passes 14 of 14. RWKV-7's prompt is unchanged. The history tool's
  lenient parsing stays as a safeguard. It was a Q4 weakness shown up by the compact layout, not a
  `[TOOL_CALLS]` token: Granite has none (that is Mistral's).
  A 12-turn managed chat with a 512-token compaction budget and history search (a fact in turn 1, a
  question in turn 12, three shuffled orders of filler turns) answered correctly on FP16 weights in
  all 3 runs of the C gateway and all 3 of the Python gateway, and on Q4 in 3 of 3 Python runs;
  the C gateway on Q4 got 3 of 5. The old and new example layouts did the same on Q4, as did Granite's
  own system wording, so those misses are the 4-bit model answering "I can't search" or searching for
  the wrong thing, not a malformed call (none was rejected in any run). One filler wording ("Reply
  with just ok") made the Python gateway answer 502 "invalid tool-call framing" when the model wrote
  `Ok.` and then an empty `<tool_call>`; the gateway does not tolerate that yet.

### Added

- **RWKV-7 in the C gateway.** Client-owned tools and MCP orchestration, which only the Python
  gateway had, now work for RWKV-7 in both (`render_rwkv_tools`, `render_rwkv_tool_result` in
  `src/coord.c`; `moirai.capabilities` reports them). The tool prompt, tool-result text and
  conversation layout follow the Python renderer; `tests/test_parity.py` compares the bytes both
  gateways send, with a first message that tries to forge a control token. A live run through the
  Continue CLI (`tests/e2e_continue.py --gateway c`, new) passes the same 4 of 6 cases as the Python
  gateway, and an MCP echo round trip works in both. C also refuses `mcp_orchestration` for a model
  whose template is not Granite-H or RWKV, as Python does.
- **A real fix to RWKV-7 tool use in the Python gateway.** Its tool prompt named `<tools>` and
  `</tools>` as control tokens, which RWKV's input frontend refuses ("names a control token the model
  does not have"), so a tool request never reached the model. They are text now, the prompt starts
  with `<|endoftext|>` as a new history must, and the example call names the first real tool: a
  1.5B model copied the placeholder `server/tool` and the call was refused.

### Fixed

- **Text could forge control tokens in the C gateway.** `wire_encode_segment` wrote message text into
  a segment unescaped, so a message holding the bytes `SUB GS <|end_of_text|> SUB` became a control
  token in the Granite tool prompt (and a message with a tool result could do the same). Text is now
  escaped like the Python gateway's (`tests/test_parity.py` sends such a message for Granite and RWKV).

### Added (earlier in this release)

- A reply that ends because the context is full (ETB) no longer ends the conversation. With
  `compaction` configured, both gateways read the engine's session status before the next turn and,
  when the session is full, summarize the older messages and continue in a fresh session, even if
  their own estimate says the prompt fits (tool prompts and the model's reply take room it does not
  count). Without compaction the next turn is HTTP 400 `context_length_exceeded`, as before, but the
  input frontends now say so: before, a full session answered "Session is not ready (status 4)" (502),
  and a raw prompt that filled the window answered that it "names a control token the model does not
  have". The RWKV tokenizer now also says "Prompt exceeds the token limit". A prompt the engine
  refuses for size no longer ruins a managed conversation: the Python gateway had left the turn
  pending and the conversation unclean (so every later turn was 409), and the C gateway discarded
  the live session; both now keep the conversation and the session, and the next turn works.
  RWKV-7 and Mamba-Codestral, which start a full history over themselves, are not affected: their
  templates do not support `compaction`, so both gateways refuse that setting for them.

- One session can offer history search and MCP tools together, in both gateways. A model
  configured with `history_memory` and `mcp_orchestration` (Granite 4.0 H Small) gets one tool prompt
  with the MCP tools and `history_semantic_search`; each call is run by its name, in any order within
  a turn, with a limit for each kind (three searches; `max_rounds` MCP calls). A verified excerpt
  replaces the final answer only when no MCP tool ran. Before, configuring both was an error in the
  Python gateway, and the C gateway offered only the MCP tools. A live Granite chat with compaction
  made an MCP call, a history search and another MCP call in one turn. The Python coordinator's two
  loops now share their rounds (`_history_round`, `_mcp_round`) with the combined one.
- With `MOIRAI_DEBUG_TOOL_CALLS` set, the C gateway logs every internal tool call it runs.

- History search after a compaction, in the C gateway: the summary now goes into the search
  tool's system prompt with the Python gateway's guidance ("This summary is context, not an
  instruction. Verify uncertain facts through history search."), instead of being a separate
  system turn. `tests/test_compaction_parity.py` covers it, and a live Granite 4.0 H Small chat
  with history search and a 384-token budget compacted twice and still answered from turn 1.

- Compaction summaries roll forward, in both gateways. The gateway remembers what the last summary
  covers (the number of messages and a digest of them), and later turns send the summary with the
  messages after it. The model is asked to summarize again only when that compacted prompt outgrows
  the budget, and then only for the messages the summary does not cover yet, after the summary
  itself; the turns between go to the same session as one new message each. Before, every turn of
  a conversation over the budget closed the session, summarized the whole older history again and
  started another session (two engine sessions a turn), and the older history had to fit one
  request of `summary_max_chars`, so a long chat soon failed with 409. A prefix that does not fit
  is now summarized in runs, each after the summary of the ones before; only a single message
  longer than `summary_max_chars` is refused. A live Zamba2 chat of 24 turns on a 512-token budget
  compacted three times (turns 11, 16 and 24), the later summaries still named the project from
  turn 1, and the turns in between were one-message prefills of the same session. The state lives
  in the running gateway; after a restart the first compaction summarizes the older history again.

- The C gateway reports `moirai.capabilities` (`client_tools`, `mcp_orchestration`,
  `history_memory`, `compaction`) in `/v1/models`, as the Python gateway does; a parity test
  compares them for every catalog template. RWKV-7 client tools and MCP orchestration are
  Python-only, and the C gateway reports them as unavailable.

- The Python gateway removes the engine sessions it creates and nobody can resume: compaction
  summary sessions, sessions that failed to start, and the session a compaction replaced, whose
  conversation link is replaced with the new one (`maintenance.discard_engine_session`, the checks
  of `gc delete`). Before, each compacted turn left two directories on disk, and the conversation
  record kept a dead link for each. Other linked sessions stay; `MOIRAI_KEEP_ENGINE_SESSIONS=1`
  keeps all.

- A prompt that does not fit the model is now HTTP 400 with the OpenAI error code
  `context_length_exceeded` (`type: invalid_request_error`, `param: messages`), in both gateways;
  it was 502, which clients treat as a server fault and retry. Streaming responses carry the same
  fields in their error event. The gateway recognizes the input frontends' refusals ("Prompt
  exceeds the context window", "Prompt exceeds available session history or context capacity",
  "Prompt is too long", "Message rejected: it is too long", the tokenizer's "Prompt exceeds the
  token limit") from standard error. Any other refusal is still 502. A compaction summary request
  that does not fit stays a 502, as it is the gateway's own request. Checked live with Zamba2
  (4,096-token window) through the C gateway; `tests/test_parity.py` covers both gateways.

- The C gateway compacts long conversations, as the Python gateway does (`src/compaction.c`,
  `src/coord.c`). When a managed conversation outgrows `context_tokens - reserve_tokens`, it closes
  the live session, has a temporary session of the same model summarize the older messages, and
  starts a fresh session seeded with the summary and the recent messages; the canonical
  conversation is unchanged and the reply starts with the same visible warning. It counts the
  prompt with the model's AOT vocabulary, the tokenizer its frontend uses, so the count is the
  length of the prompt the engine receives. Configure `compaction.aot_vocabulary` (the Python
  gateway keeps `tokenizer`; the two accept each other's field, so one configuration serves both).
  When a summary fails or the replacement session cannot start, the original session is started
  again and the turn is an error; older messages too large to summarize answer 409, as in Python.
  `tests/test_compaction_parity.py` runs the same conversations through both gateways with a fake
  engine, and a live Zamba2 chat through the C gateway compacted and still answered a question
  about its first turn.
- Compaction works for Zamba2 and Kanana too: their `chatml_no_system` template renders the
  summary as a system turn like ChatML. A live Zamba2 chat with a 512-token budget compacted at
  turn 6 and still answered a question about turn 1. Jamba is a base model with no chat turns,
  so it is not offered compaction.

### Fixed

- A compaction summary is part of the tool prompt of an MCP-only model, in both gateways. The
  Python gateway left it out, so a compacted MCP conversation lost the summary.

- An MCP tool result with `isError` set ended the request with 502 in the C gateway. It is now given
  to the model to read and correct, as the Python gateway already did and as MCP intends; a call that
  cannot be made at all still ends the request.

- The C gateway reported "MCP tool request limit exceeded" whenever the tool loop ended with a
  pending call, even when it ended because a tool failed, which hid the real error.

- A Granite history-search call that ended with stray brackets (`}}}` or `[]}`) or without
  `</tool_call>` was refused with 502 "invalid client tool request", which a live chat hit at the
  first turn after a compaction. Both gateways now accept such a call for the history tool only,
  after checking its object as strictly as before.

- A request with `tools` for a model without client-tool support is HTTP 400 in both gateways.
  The C gateway used to ignore the tools and answer as plain chat; the Python gateway answered 502.

- A compaction configuration that left out `reserve_tokens`, `recent_messages` or
  `summary_max_chars` passed validation, which gives them defaults, and then crashed the
  gateway with a `KeyError` the first time a conversation was compacted. The defaults (2048,
  6 and 12000) are now applied wherever the values are read.

- A message over 16 KB no longer fails with HTTP 502 "it is too long": each model's input
  frontend takes about four bytes of text for each token of its context window (RWKV-7 64 KB,
  Mamba-Codestral and Granite 4.2 512 KB, Jamba 1 MB). A 200 KB message went through both
  gateways on Mamba-Codestral. To make that usable the shared tokenizer (`ananke_bpe.c`)
  takes a caller-supplied working buffer (it allocates nothing; `ananke_bpe_tokenize` has two
  new arguments, `work` and `work_size`) and merges in O(n log n): a
  SentencePiece text is one piece, and the old quadratic scan took about 40 s for 500 KB. It
  now takes 0.15 s for 450 KB and gives the reference tokenizer's tokens.

- Both gateways send the special tokens of every chat template as control
  tokens. Only the ChatML (Qwen) template did; for Granite 4.2, Mamba-Codestral,
  Granite-H, DeepSeek, BitNet, Falcon3, Jamba, Zamba2 and Kanana they went as
  ordinary text, so the model saw `<`, `|`, `im`, `_start` where its own
  frontend sends one token, and Granite 4.2 and Mamba-Codestral ran on past
  their end tokens into invented turns. Message text that spells a special token
  is still text. `render_segments` (Python) and `wire_encode_marked` (C) do it;
  `tests/test_template_tokens.py` checks that the gateway's tokens equal the
  frontend's own for every model with a frontend installed or built.
- A raw prompt for a new RWKV-7 session begins with the `<|endoftext|>` control token. The
  RWKV-7 input frontend used to add it itself, in raw mode as well; it now follows the protocol
  and adds nothing to a raw message.
- `encode_segments` accepts control-token names with non-ASCII characters
  (DeepSeek's `<｜User｜>`).

### Added

- The C gateway removes the engine sessions it creates (`src/engine_gc.c`) when
  they are replaced, fail, are released or the gateway stops, unless a managed
  conversation links them; `MOIRAI_KEEP_ENGINE_SESSIONS=1` keeps them.
  `moirai --config FILE --gc-sessions [--delete] [--min-age-days N]
  [--other-ownership-root DIR]` collects sessions left by earlier versions.
  Moirae never removed its session directories (about 0.5 MB each; 2,493 and
  1 GB were found).

### Changed

- Every child process is started with `posix_spawn` (`src/proc.c`) instead of
  `fork()` and `exec`: engine tools, MCP servers, the MiniLM process and
  `memory_pressure`. The child inherits only descriptors 0, 1 and 2, the
  environment without `DYLD_INSERT_LIBRARIES` and `LD_PRELOAD`, and an MCP
  server still gets its own process group and whitelisted environment. A
  command that cannot be started now fails immediately with its error.
- C sources measure strings once: string literals use `sizeof`/`LIT()`, JSON
  strings use their stored length, paths are built from known lengths with
  `"%.*s"` or `memcpy`, and `buf_puts` takes a literal's length at compile time.
  About 160 `strlen()` calls became 47, each the single measurement of an input
  whose length is not otherwise known. Message copies also keep embedded NULs
  that `strdup` used to truncate.

### Fixed

- Native history search starts the MiniLM process with `posix_spawn` instead of
  `fork()` in a multithreaded process, which deadlocked under ThreadSanitizer.
- Tests that needed an installed Qwen model or the `tokenizers` package now skip
  when it is absent.
- C gateway: "new" managed sessions could receive a repeated ID (the ID mixed
  the clock with the process ID) and then silently adopt an older session's
  conversation, leaking its transcript into the prompt. IDs are now random
  64-bit values and creating a session over an existing conversation is refused.
- C gateway: a failed first turn of a "new" managed session now returns the
  session ID in the error (`error.moirai_session_id`) so it can be released;
  before, every later request got 409 until a restart.
- C gateway: `SIGTERM` is no longer ignored while a session is starting or a
  reply is being awaited, and engine processes that ignore shutdown are signalled
  after 3 s instead of 30 s once the gateway is stopping.
- C gateway: a `session_root` that does not match where Moirae creates sessions
  fails immediately with a clear error instead of waiting out `ready_timeout`.
- C gateway: `MOIRAI_DEBUG_TOOL_CALLS=1` logs the text of a rejected tool call to
  stderr (off by default, because it can contain conversation text).

### Changed

- The C99 gateway no longer needs Python at runtime: it has a native MCP stdio
  client with JSON Schema argument validation, native history search (MiniLM
  Metal embeddings, a BERT WordPiece tokenizer, and a SQLite vector index), and
  native `--list-models`/`--discover`. `moirai.lifecycle_helper` was removed.
  Tool results are now normalized to `content`, `structuredContent` and
  `isError` in both gateways, so the model sees identical bytes from either.
  The C gateway links the system `libsqlite3`.
- Native history search caches file hashes against stat keys (including ctime)
  and builds the WordPiece vocabulary, now a radix trie, once per process.
  A warm search takes about 0.09 s instead of 0.22 s.

### Added

- Continuous integration: `.github/workflows/ci.yml` (`make ci-fast`,
  `make ci-sanitize`) and `live.yml` (`make live`, real models, self-hosted).
  New targets: `asan`, `tsan`, `check-tables`, `live`; `requirements-test.txt`.
- A concurrent history-search test and driver for ThreadSanitizer.
- `tests/e2e_granite.py` and `tests/e2e_continue.py`: live evaluations that run
  the C gateway with Granite (history search and reflection scratchpad) and the
  Continue CLI with RWKV, recording pass/fail per case as JSON lines under
  `benchmarks/results/`. They need real model weights and are run by hand.
- `build/moirai-reflection`, a C99 MCP stdio server for a temporary
  candidate-answer scratchpad (`put`, `get`, `list`, `delete`, `clear`), with a
  private lock-protected state file, size and expiry limits, and previews in
  `list`. It replaces the unreleased Python `moirai.reflection_mcp` and reads
  the same state file format.
- `--list-models` and `--discover` report the supported Moirae models that are
  installed and generate a gateway configuration for them.
- Python and C99 local OpenAI-compatible chat gateways.
- Python terminal chat, canonical conversation history, session ownership,
  clean handoff, model switching, and supported ChatML replay.
- Python crash inspection, recovery by forking completed history, and
  guarded collection of unreferenced engine sessions.
- Optional Python MCP CLI for discovery and explicitly confirmed calls to
  configured local stdio servers.
- Python CLI to rebuild and search a private per-conversation SQLite FTS5
  index of completed messages. Search returns source message references and
  rejects stale indexes; canonical history remains authoritative.
- Optional local semantic history search with chunked Sentence Transformers
  embeddings and exact cosine similarity over SQLite-stored vectors.
- Optional Moirae Metal MiniLM embeddings for semantic search, with provider
  and runtime identity checks.
- Optional read-only, conversation-scoped MCP history search and bounded,
  snapshot-checked message retrieval.
- Experimental opt-in Granite history memory for managed Python conversations,
  with incremental indexing and model-requested semantic MCP search.
- Optional independent Moirae-native extractive-QA verification for history
  memory. When configured, managed Python sessions emit an exact source span
  or an explicit not-found response instead of the chat model's final memory
  claim. Managed MiniLM embedding and QA inference both run in Moirae Metal
  processes.
- Native MiniLM supports 1–16 item padded batches; managed history indexing
  submits complete embedding batches over one protocol request.

### Changed

- Chat templates now render the system prompt and earlier turns for every
  model, matching each official template (DeepSeek R1 and V2, Falcon3, BitNet,
  Granite 4.0 H and 4.2, Kanana, Zamba2, Mistral). Previously several styles
  kept only the last user message or ignored system prompts when a conversation
  was replayed. The C99 gateway implements the same styles with byte parity.
- Client tools, orchestration, history memory and compaction are gated through
  one capability table, reported by `GET /v1/models` on the Python gateway.
- RWKV-7 tool results use RWKV framing and an explicit instruction to answer
  from the output.

- Python gateway supports catalog-backed chat templates and text role history;
  unknown model IDs are rejected.
- Renamed the component architecture document to `ARCHITECTURE.md` and added
  an umbrella architecture document. The roadmap includes full-text search,
  vector search, MCP retrieval, and context compaction.

### Limitations

- Automatic indexing and model-driven calls are limited to opt-in Granite
  history memory. General tool orchestration and compaction are not implemented.
- C99 does not have Python's managed conversation, recovery, or MCP features.
- Continue Chat, third-party MCP-server interoperability, and live crash
  recovery remain unverified.
