# moirai

Coordinator, interface and UI.

The first milestone was an OpenAI-compatible gateway on localhost, so an open source chat UI (Open WebUI, LibreChat, Chatbox, ...) can talk to a [moirae](https://github.com/skypepolus/moirae) engine. Baseline gateway chat uses only the Python 3.9+ standard library and drives moirae solely through the wire protocol ([ananke/docs/PROTOCOL.md](https://github.com/skypepolus/ananke)); optional MCP and history memory features have separate dependencies.

The gateways (a Python reference and a C99 runtime) speak only their own protocol, [NATIVE_PROTOCOL.md](NATIVE_PROTOCOL.md), over a Unix socket; they have no HTTP endpoints. The installed OpenAI proxy is a C99 binary (`moirai-proxy`); `python3 -m moirai.proxy` remains the Python reference used for parity and development. The proxy is the program that listens on the network and translates to the gateway. See [ARCHITECTURE.md](ARCHITECTURE.md) for the request flow and session lifecycle, [PHASE.md](PHASE.md) for the current coding-assistant/MCP phase, [ROADMAP.md](ROADMAP.md) for planned milestones, and [CHANGELOG.md](CHANGELOG.md) for changes.

## Run

```bash
cp moirai.example.json moirai.json     # point it at your built moirae binaries
python3 -m moirai --config moirai.json             # the gateway: the native socket $MOIRAI_PATH/run/moirai.sock
build/moirai-proxy --port 8888                     # the OpenAI endpoint: http://127.0.0.1:8888/v1
```

In the chat UI add an OpenAI-compatible connection with base URL `http://127.0.0.1:8888/v1` and any API key. (The ananke
dashboard starts both, the proxy on port 8888 unless you turn it off or choose another port.)

The proxy's endpoints: `GET /v1/models`, `POST /v1/chat/completions` (streaming and not), `GET /health`, `GET /ready`.
The gateway itself has none: it listens on its socket only, and `moirai-chat` and the dashboard use that socket.
Below, OpenAI fields, HTTP status codes, SSE, and `/v1` paths describe the proxy-facing behavior; the gateway side uses
the native operations in [NATIVE_PROTOCOL.md](NATIVE_PROTOCOL.md).

Validate configuration without launching a model or a socket:

```bash
python3 -m moirai --config moirai.qwen.json --check-config
```

### Supported models and discovery

Moirai knows the install layout of every model Moirae serves (Qwen 2.5 32B and
72B, DeepSeek-R1-Distill Qwen 32B and Llama 70B, DeepSeek-V2-Lite, Kanana-2,
Granite 4.0 H Small, Granite 4.2 8B and 30B, Mamba-Codestral, Zamba2, Jamba,
BitNet, Falcon3 1.58bit, and RWKV-7). Rather than hand-writing a configuration
for each, list what is installed and generate one for exactly those models:

```bash
python3 -m moirai --list-models                      # every model, installed or missing files
python3 -m moirai --discover > moirai.discovered.json
python3 -m moirai --config moirai.discovered.json    # or build/moirai (C99 gateway)
```

The C99 gateway answers `--list-models`, `--discover` and `--prefix DIR` itself,
so `build/moirai --discover > moirai.discovered.json` needs no Python.

A model counts as installed only when its session tools, frontends, backend,
Metal kernel library and weights are all present, so a discovered
configuration passes the strict executable preflight. IDs are
`<template>-<precision>` (for example `granite-4.2-8b-q4_k_m`); ternary BitNet
and Falcon3 and RWKV-7 have a single ID. `--prefix` selects a different Moirae
install prefix (default `~/.moirae`). The BF16 master weights of BitNet and
Falcon3 and the generic `deepseek-r1` alias have no engine and are not listed.
RWKV-7 selects FP16 or Q8_0 from its weights file (`MOIRAE_RWKV7_WEIGHTS`), so
discovery lists the FP16 file under `~/.moirae/weights`.

The proxy's `GET /v1/models` reports what each model supports under `moirai.capabilities`
(`client_tools`, `mcp_orchestration`, `history_memory`, `compaction`, `reasoning_control` and `vision`), for both
gateways. Client-owned tools and MCP orchestration are available for Granite 4.0 H
Small, Granite 4.2 (8B and 30B), RWKV-7, Qwen3.8 and Qwen3.5 (see "XML tool
calls" below), in both gateways (history search is Granite's and Qwen's, see
"History search for Qwen3.8" below). A request with tools for any other model is refused
with HTTP 400 (before, the C gateway ignored the tools and the Python gateway
answered 502).

**Qwen3.8 and Granite 4.2 think by default, and a request can choose.** A model with `reasoning_control` takes
`enable_thinking` (`false` starts the reply after an empty, closed `<think>` block) and
`reasoning_effort` (`xhigh`, the default, `medium` or `low`: a system instruction for Qwen and a
last-user-turn suffix for Granite 4.2), at the top level of the request or in `chat_template_kwargs`, as Qwen's own
tooling sends them. Any other value is an HTTP 400; a model without `reasoning_control` ignores both.
This capability means thinking is **switchable**, not that only these models can produce reasoning.
DeepSeek R1 starts in reasoning and Muse Glimmer can select a reasoning channel during its reply.
The thinking choice applies to every turn, in
a live session too (a later turn goes to it as a continuation of the history, not a new prompt). The effort is
part of the system turn that opens a conversation, so another effort starts a new engine session, and a
managed conversation keeps the effort of its first turn.

**Qwen3.5-27B** (catalog `qwen3.5-27b`, the engine's `make qwen3_5_v35_all`) takes the same requests, pictures and videos,
with its own chat template (checked against the official Jinja one): no reasoning-effort line, so `reasoning_effort` is
checked but changes nothing; and an earlier reply keeps its reasoning only after the last user message. A live
session still holds the reasoning of its earlier replies (it is not re-read), so a conversation that is replayed into a
new session, by a restart, a compaction or a model switch, renders without it, as the template does.

**Qwen3.8-27B reads pictures and videos.** A model with `vision` takes `image_url` parts in user messages, as OpenAI
clients send them: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` (or the URL as a
string), mixed with text parts in the order they should be read. Only base64 `data:` URLs are taken (PNG, JPEG, GIF,
WebP, BMP or TIFF; the gateway never fetches a URL), at most 16 MiB each; a request may be up
to 32 MiB. **Videos** come the same way as `video_url` parts (the form vLLM uses, which OpenAI does not define):
`{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`, an MP4 or QuickTime movie of at most
20 MiB; at most 16 pictures and videos to a request, of them 2 videos. The engine samples the video (2 frames a
second, see `ananke/docs/PROTOCOL.md`) and puts the time before each pair of frames, so the model can say when
something happens. The gateway keeps the bytes in a bounded in-memory store under their SHA-256, leaves the file in the
engine session when it sends the prompt, and the engine's input frontend turns it into the model's tokens
(`FS name SUB`). Conversation records hold a short marker, never the bytes (a video's name starts with `v`). A picture or video
in any other role, a request with them for a model without `vision`, and anything else that is not allowed is an
HTTP 400. Summaries and searches see "[picture]" or "[video]" where a message had one, and the window is charged up to
1,282 tokens a picture and 8,192 a video (a clip of half a minute at 640 x 360 takes about 7,000; the gateway does not
decode it, and the engine refuses one that does not fit its window); a conversation whose pictures the gateway no longer
holds (after a restart) cannot be replayed into a new engine session, and the client sends them again.

The native `hello` reports gateway liveness, and `ready` (with an optional `model`) reports active or selected model
readiness. The proxy's `/health` and `/ready` are those, with HTTP 503 for a gateway that is gone or a model that is not
loaded or unhealthy. Readiness responses do not expose configured command arguments or paths.

## Continuous integration

There are no GitHub Actions workflows for now (`ci.yml` and `live.yml` were removed; commit `f5a5398` has them). The
tiers they ran are Makefile targets you can run locally (set `CC="xcrun --sdk macosx clang"` on macOS and install
`requirements-test.txt`):

```bash
make ci-fast       # build, the whole test suite, Unicode-table drift check; needs no model
make ci-sanitize   # AddressSanitizer + UBSan, then ThreadSanitizer, over the C gateway and tools
make live          # real Granite through the C gateway: history search and reflection scratchpad
make fuzz          # the fuzz harnesses in tests/fuzz under ASan and UBSan (FUZZ_RUNS=20000 runs each)
```

Tests that need model weights skip themselves, so `ci-fast` works on a machine
with nothing installed. The removed `live.yml` ran `make live` weekly and on demand on a self-hosted runner labelled
`moirae-weights`. The C sources include `../ananke`, so a workflow has to check out both repositories side by side.

Run the Python compatibility/security release gate with:

```bash
make release-check
```

Build the native tokenizer-count utility with:

```bash
make build/moirai-token-count
printf 'hello world' |
  build/moirai-token-count ~/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin
```

It links Ananke's shared AOT BPE runtime directly. The C gateway counts tokens with the same
runtime for its own conversation compaction (`compaction.aot_vocabulary`); the Python
gateway counts with Python `tokenizers` (`compaction.tokenizer`).

See [COMPATIBILITY.md](COMPATIBILITY.md) for the supported-client matrix.

The C99 gateway includes configuration preflight, readiness, metrics, and bounded
admission. The proxy, not either gateway, owns network authentication and origin
policy. The C gateway runs
without a Python process: it speaks MCP over stdio itself (`src/mcp.c`, with
argument validation in `src/schema.c`), searches conversation history with
Moirae's MiniLM embedder and a private SQLite index (`src/history.c`,
`src/wordpiece.c`), discovers installed models (`src/registry.c`), and compacts
long conversations (`src/compaction.c`). It statically links the vendored SQLite
amalgamation in `third_party/sqlite` and Ananke's tokenizer. The Python-only
ownership commands remain Python-only until their state machines are ported
and validated separately. An MCP server it launches may itself be written in
any language, including Python.

The native MCP client supports newline-delimited stdio servers and checks tool
arguments against a JSON Schema subset (`type`, `enum`, `const`, `properties`,
`required`, `additionalProperties`, `items`, bounds, `pattern`, `allOf`,
`anyOf`, `oneOf`, `not`, local `$ref`). A tool whose schema uses a keyword
outside that subset is refused rather than called unchecked. The native history
index uses its own embedder identity, so switching between the Python and C
gateways rebuilds a conversation's index once.

The index identity depends on the SHA-256 of the embedding model directory,
the `minilm` executable and library, and the weights. The gateway caches each
hash against the file's stat key (device, inode, size, mtime and ctime) and
reads a file again only when that key changes; ctime cannot be set from user
space, so restoring an old mtime does not hide an edit. A file modified within
the last two seconds is never trusted from the cache. The cache lives in the
gateway process, so the first search after a start reads the weights once
(about 90 MB). The WordPiece vocabulary, a radix trie, is built once and shared
until `vocab.txt` or `tokenizer.json` changes.

The gateway has no network listener and so no authentication of its own: reaching its socket needs its own user (the
directory is `0700`, the socket `0600`, and a peer of another user is closed). Whatever listens on the network is the
proxy, which binds to loopback by default and refuses another host without a bearer token (`--auth-token-env`) and explicit
origins (`--allowed-origin`). It reads `host`, `port`, `allowed_origins` and `auth_token_env` from the same configuration
file a gateway reads (the gateway ignores them):

```json
{
  "host": "0.0.0.0",
  "auth_token_env": "MOIRAI_BEARER_TOKEN",
  "allowed_origins": ["https://client.example"]
}
```

Start the proxy with `MOIRAI_BEARER_TOKEN` already present in its environment and send `Authorization: Bearer ...`. This is
an HTTP trust boundary only; place the proxy behind appropriate transport encryption when crossing untrusted networks.

## Native terminal chat

The Python terminal UI runs a dedicated local Moirae session directly, without
the gateway or third-party packages. Its selected model must have a
configured shutdown command:

```sh
python3 -m moirai.terminal --config moirai.qwen.json --model qwen2.5-32b-q4
```

It streams replies. Type `/help` for commands, `/paste` for multiline input,
or `/file PATH` to attach an explicitly selected UTF-8 file (up to 256 KiB) to
the next message. Paths containing spaces must be quoted. `/model ID` switches
models within the conversation, and `/title TEXT` sets its optional title
(`/title` clears it). `/quit`, EOF, SIGINT,
or SIGTERM shuts down the session. No workspace files are edited and no commands or tools
are executed on the model's behalf. An unsuccessful shutdown is reported and
requires inspection before resuming.

The UI prints the Moirai conversation ID. After a clean shutdown, resume it
with a configured model and the same conversation ID:

```sh
python3 -m moirai.terminal --config moirai.qwen.json \
  --model qwen2.5-32b-q4 --resume 0000000000000001
```

Replace the example ID with the printed ID. A matching linked Moirae session
reloads its token history and rebuilds the KV cache. Otherwise Moirai creates a
new engine session and replays the conversation on the next user message, subject
to the replay restrictions below. The terminal does not yet display old messages.
Configuration hashes cannot detect changed binary or weight contents; those
must remain compatible with a reused engine session.

The Python gateway and terminal UI coordinate ownership of a given session,
but do not enforce a limit on different models running simultaneously. Check
available resources before starting another model. The UI and handoff have
fake-engine coverage. A live Qwen terminal-to-gateway handoff and a
32B-to-72B-to-32B replay round trip have also been exercised.

### Native protocol socket

`python3 -m moirai --config FILE [--socket PATH]`, or `build/moirai --config FILE [--socket PATH]`, serves the gateway's own
protocol, [NATIVE_PROTOCOL.md](NATIVE_PROTOCOL.md), on a Unix socket (`$MOIRAI_PATH/run/moirai.sock` when `--socket` is omitted, or
`"socket"` in the configuration; mode 0600 in a directory that only you can use, one gateway per socket, a peer of another
user is closed). The socket is the only way in: there are no HTTP endpoints, no `--host`/`--port`, and no bearer token or
CORS in a gateway. Both gateways serve it (`moirai/native.py`, `src/native.c`), held to the same recorded exchanges
(`tests/native/`, `tests/test_native_recorded.py`); the proxy below is its network adapter and works against either gateway.
Both gateways use a **10-second inactivity timer** once the engine accepts a
prompt, including the wait for the first token. There is no total time limit
on prefill, replay or generation. Higher completed-work counts, nonempty
reply text and control tokens reset the timer. Duplicate counts, raw bytes
and incomplete frames do not. A stalled engine is stopped without waiting
for its shutdown helper. Model startup (`ready_timeout`), queueing and tool
execution have separate limits. `reply_timeout` can request a shorter idle
window; larger values in older configurations are capped at 10 seconds.

`moirai-chat` shows `prefilling` for new input and `replaying` for history
being read again, including a transcript rendered into a fresh session.
The terminal updates one line about once a second as work completes;
redirected output gets separate lines. Percentages describe the pending
work, not the full context or time remaining. Upgrade the engine, output
frontend, gateway and chat client together: a silent older engine can time
out during a long prompt.

### OpenAI proxy

`moirai-proxy --port 8888` (`make install` puts the C99 binary in `$MOIRAI_PATH/bin`, default `~/.moirai/bin`, beside
`moirai-chat`; from a checkout, `build/moirai-proxy` is the runtime and `python3 -m moirai.proxy` is the reference
implementation) is an OpenAI-compatible HTTP server in front of the native socket above. The socket is the default one
unless `--socket PATH` says another. The C proxy supports explicit `moirai_session_id` requests and, by default, the
persisted stateless managed transcript mapping; `--stateless unmanaged` keeps one unmanaged turn per request. The port is
yours to choose (the dashboard uses 8888 by default), and the proxy says so when it cannot listen. `make install-proxy`
installs the C runtime; `make install-proxy-python` installs the reference launcher for parity tests. It is the program that listens on the
network: it owns the OpenAI shapes (messages, `tool_calls`, finish reasons, errors and HTTP statuses), `--auth-token-env`,
`--allowed-origin` (repeatable) and CORS, and refuses a non-loopback host without both; `--config FILE` takes a gateway configuration's
`host`, `port`, `allowed_origins`, `auth_token_env`, `socket` and `stateless`. It serves `POST /v1/chat/completions`, `GET /v1/models`,
`/health` (503 when the gateway is gone) and `/ready`; the native protocol's conversation, event, approval and metrics operations are
**not** passed on (they reveal the history; `moirai-chat` and the dashboard use the socket for them).
An effective newest user message made of a leading `/` followed by printable ASCII text is rejected locally with HTTP
400 and `error.code` `unknown_command`; slash commands are only implemented by `moirai-chat`. Older transcript text and
trailing tool results are not treated as commands.

`moirai_session_id` ("new" or an ID) is a managed turn, with the ID in the response and in `X-Moirai-Session-Id` as on the
gateway. Any other request replays its transcript, and `--stateless` (or `"stateless"` in the configuration) says what
becomes of it. `managed` (the default) maps it onto a managed conversation, so that a client that knows nothing of sessions
gets the conversation record, compaction, memory and the checkpointed resume. `unmanaged` runs one **unmanaged** native turn
(`messages[:-1]` as the history, the last message, or the run of tool messages at the end, as the input), which is what the
gateway's plain request is, and keeps no record and never compacts. Under `managed`: the proxy fingerprints (model, then each message) the transcript it sent to a
conversation and the reply it got, and a request whose earlier messages match continues that conversation with only its
new tail and `expect_messages`. If a client such as Continue truncated only the beginning of its transcript, an exact miss
also tries a proxy-only suffix match: the retained earlier `user` messages must be a strict suffix of one conversation's
longer user-history hash chain. A unique match continues that conversation with only the newest input and
`expect_messages`; equal-length histories, ambiguous matches and tool-result continuations do not use this relaxed path.
Otherwise it starts a `new` conversation seeded with the transcript (`history`; a tool
result that has no conversation to continue is not seeded); and when the gateway refuses either (a conversation that
changed, a restart, a model that cannot take a seed, a conversation open elsewhere) it runs the request unmanaged as it
did. A reply's reasoning and surrounding blank space do not matter to the match, and a fingerprint is used once, so a
regenerated or edited request starts a conversation of its own. The gateway holds one conversation open: the proxy
releases the one it left before it uses another (never one that is answering), and answers `429` with `Retry-After` when
another chat's reply is in progress (a request waits up to 30 s for it, as the gateway's own queue does, then gets `503`
with `Retry-After`); a managed reply has `X-Moirai-Session-Id`. The fingerprints, and the conversation the proxy left open, are kept in
`proxy-mapping.json` beside the gateway's socket (`--state FILE`, `"state"` in the configuration, `--state off` for no
persistent file while retaining the in-memory mapping until that proxy exits;
mode 0600, only hashes, conversation IDs and counts). The retained user chains are private mode-0600 files under
`FILE.users` (by default `proxy-mapping.json.users`), one per conversation, with at most 128 user-content hashes; no prompt
text is stored. Per-file locks protect concurrent proxy workers, and a restarted proxy can still recognize a truncated
client transcript. Keep one proxy per gateway. Because a managed conversation adds the gateway's default
system prompt and runs its memory and MCP tools, replies can differ a little from an unmanaged turn (a Qwen3.8 answered
"The secret ticket is TKT-4471." where the unmanaged turn said "TKT-4471"). It was run against real Qwen3.8-27B (Q4_K_M)
through the C gateway before it became the default; see ROADMAP, Phase 17, for what that showed. Filtering replayed
assistant/tool content is still separate work. Notes on the OpenAI shapes: the `developer` role is always a system message; a
`chat_template_kwargs` that is not an object is always refused; an error before the first event (a prompt that does not fit,
a full queue) is a real HTTP status also for a streamed request; an error in a stream has `type: moirai_error` and no
finish chunk after it; and `--reasoning think` (the default) writes reasoning into `content` with `</think>` before
the answer, while `--reasoning field` puts it in `reasoning_content`. A client that goes away is noticed at
the next chunk written, so while the model is silent its reply runs on (the gateway drains it). When a client supplies
tools without choosing a reasoning effort, the proxy uses `low` rather than Qwen3.8's `xhigh` default; an explicit effort
wins, and `enable_thinking: false` disables thinking. Every managed Muse profile starts a rolling compaction
checkpoint at 524,288 tokens, half of Muse's 1,048,576-token context; `/compact` can force the same checkpoint earlier.
Granite 4.2 30B KIVI-8 uses the same managed flow; `/compact` can force its
rolling checkpoint before the automatic 262,144-token boundary.
Qwen3.8 and Muse Glimmer may return at most eight client-owned
calls in one reply (four for gateway-owned MCP calls), within a 16 KiB aggregate call-body limit. Muse uses its native
ATEM `<atem:function_calls>` messages and named `assistant to=TOOL` / `tool TOOL` recipients; the gateway validates
the call's allowed name, argument types, required fields, and schema properties before returning an OpenAI
`tool_calls` response. The chat clients put the limit first in
the `edit_file` description and require large edits to continue in later tool rounds instead of repeating an oversized
payload. When a client-owned call cannot be read, the gateway rolls Qwen3.5/3.8
and the Muse profiles back to an in-process pre-prompt checkpoint and asks for
one corrected call. Other engines or unavailable checkpoints use a fresh canonical replay as the fallback. If
the corrected call also fails, the gateway returns `invalid_tool_output`. Neither malformed output nor the repair-only
instruction is committed, and a repaired live session is not advertised as an exact resumable engine link after release.
`tests/test_proxy.py` runs
the proxy against a gateway, and `tests/test_parity.py` and the other gateway tests drive both gateways through it.

### Chat client for a running gateway

`moirai-chat` is a C99 chat client that lets the gateway keep the conversation; `python3 -m moirai.chat` remains the
Python reference with additional interactive commands and event handling. It
talks to the gateway's native protocol on its Unix socket, on the same machine: `--socket PATH`, or `--home ABSOLUTE_PATH`
for `PATH/.moirai/run/moirai.sock`, or `$MOIRAI_SOCKET`, or the gateway's default socket
(`$MOIRAI_PATH/run/moirai.sock`, otherwise `~/.moirai/run/moirai.sock`); it says so when there is none. The chat clients
deliberately ignore `$MYTH_OF_ER_HOME`, so `--home` is the explicit option for test installations. There is no
HTTP mode, so a chat client on another machine is an OpenAI client of the proxy:

```bash
moirai-chat --model qwen3.8-27b-q4_k_m                               # a new conversation
moirai-chat --home /tmp/my-test-home --list                          # use /tmp/my-test-home/.moirai
moirai-chat --list                                                   # the newest conversations
moirai-chat --last                                                   # go on with the newest
moirai-chat --resume 09B4                                            # or one, by a prefix of its ID
moirai-chat --resume 09B4 --no-workspace                             # do not restore the one it remembers
```

The installed C client supports model listing/selection, list/resume/last/history, streamed turns, reasoning, titles,
copy-on-write `/fork` sessions and explicit `/compact` checkpoints,
client-owned workspace tools and terminal/gateway approvals. It follows the
private event stream only while an explicit `/compact` is reasoning. It
currently supports `read_file`, `search`, `memory_status`, `edit_file` and
`run_command`; general event subscription and additional commands remain in the Python client. Use
`make install-client-python` for the full reference client.
Ordinary model text is streamed as it arrives even while client tools are
available. Tool bodies remain private. In an interactive terminal the client
marks pre-tool text as provisional; if validation rejects that attempt, the
gateway sends a `retract` frame. An interactive `moirai-chat` terminal saves
the cursor before the first provisional character (`ESC 7`) and, only on a
reject, restores it and erases forward (`ESC 8 ESC[J`). Thus the broken output
does not need to be redrawn immediately and is removed before the repair
streams. Noninteractive output is buffered only until the call-or-final
decision, so captured transcripts receive neither escape sequences nor
retracted text.
Approval prompts escape terminal control characters. Edit prompts include a bounded diff, and `--approvals both` lets
the terminal or dashboard answer first through the gateway's approval record.

`make install` installs the C binary as `moirai-chat` (`$MOIRAI_PATH/bin`, default `~/.moirai/bin`).
`make install-client` installs just that, and `make uninstall` removes it. `make install-client-python`
instead installs the Python reference launcher under the same command name.

Each message is sent as the one new user message of a managed conversation, so the gateway's history search,
compaction, replay and wake-ups all apply. Both clients show reasoning in gray on a color terminal, without printing
the control markers. This applies to Qwen3.5/3.8, Granite 4.2, DeepSeek R1 and the Muse Glimmer profiles.
`NO_COLOR` or redirecting output disables the color, not the text.

`--hide-reasoning` hides reasoning in live replies, `/history`, `/resume`, `--resume` and `--last`, including
the C client's `/web` view. The Python client can also change the display with `/reasoning show|hide`.
Saved assistant messages are split at their reasoning markers; an unmarked message stays visible. This is a
display preference, not redaction: the gateway keeps the original transcript for replay. To turn off generation
of reasoning on a model with `reasoning_control`, use `--no-think` instead.

The client prints tool calls and their results as they happen.
`--tool-rounds N` (or `--max-tool-rounds N`) overrides the client-side limit for one model request; the default
is 256. Reasoning frames are printed and flushed as the model emits them, even while a client-owned call is still being
validated. Before an approved `run_command` executes, the client prints and flushes `[run_command] start`; stdout and
stderr are then written live to the terminal; and immediately after it exits (or times out) the client prints and
flushes `[run_command] end`, with only the final status line repeated after live output. A command that is refused or
fails before it runs shows its error with no boundaries. The C client's `/help` lists `/list`, `/new`, `/resume`,
`/compact`, `/history`, `/model`, `/title`, `/tools`, `/web`,
`/fork` and `/quit`. `/web [PORT]` (default 28888) starts a read-only web UI on
`127.0.0.1` only, printing its URL and a single-use OTP that expires after
10 minutes; `/web off` stops it. The page mirrors the terminal's shared
conversation (history, state, and a live transcript over server-sent events),
but sending messages and approving tools stay on the terminal. The Python
reference also has commands such as `/events`, `/file` and `/paste` and
displays wake-up events. The socket's permissions are its access control; the
Python client has no HTTP mode.
`tests/test_chat_c.py` and `tests/test_chat_client.py` exercise the respective clients against both gateways.

**A reply that stops in the middle.** An engine ends a reply at its generation ceiling: 8,192 generated tokens, unless
`MOIRAE_QWEN_MAX_GEN_TOKENS` says otherwise in the backend's environment, which it inherits from the gateway (and the
gateway from what started it; `moirai-chat`'s own environment is not read for it). A Qwen3.8 reply's reasoning counts
toward the ceiling. The gateway reports such a reply with `finish: length`, but neither client shows that yet: the
text stops and the prompt returns. A conversation started without `--effort` has Qwen3.8's `xhigh`, and its reasoning
about a coding task can take the whole ceiling (seen live: three replies of 8,192 tokens that were reasoning from
beginning to end, with no answer and no tool call). The next message does not continue the reply that was cut: it
opens a new one, which reasons again. Until the clients say so and a reply can be continued, start the chat with
`--effort low` (or `--no-think`), raise the ceiling where the gateway is started, or tell the model to stop planning
and act.

**Tools for coding (Qwen, Granite-H and RWKV-7 models).** `--workspace DIR` gives the model five tools that run on the client's machine, in
`DIR`, and not on the gateway (the gateway receives only the tool results the
client sends). `moirai-chat`
connects to the gateway's private Unix socket and therefore runs as the same
effective user; an OpenAI client reaches the proxy over HTTP and may execute its
own tools on another machine.

| tool | does | asks you |
| --- | --- | --- |
| `read_file` | a file, whole or by line range (a long one in parts) | no |
| `search` | a regular expression in the text files, or the files that match a glob (`.git`, `node_modules`, ... skipped) | no |
| `edit_file` | replaces one exact piece of text (it must occur once), or creates a file | yes, with the diff |
| `run_command` | a shell command in `DIR`, with a timeout (60 s, at most 1,800) and capped output; `suspend: true` asks for the model to be stopped meanwhile (below) | yes |
| `memory_status` | the free memory of the machine **the model runs on** (the gateway's), as a percentage and a level | no |

Files must lie inside `DIR`; the C client uses descriptor-relative checks and does not follow symlink path components.
A command is **not** confined: it is a shell command
with your rights, which is why it, like an edit, is approved by you: `y`, `n`, or `a` to approve that tool for the rest
of the session in terminal approval mode. `--yes` approves terminal-mode requests without asking; without it and
without a terminal, terminal-mode edits and commands are refused. At the prompt for a command you can also answer `s` to approve it and have
the gateway stop the model while it runs (see below), whether or not the model asked, and whatever the memory and the
command's length: it is your choice. (`--yes` and "always" do not ask.) `--read-only` offers only `read_file`, `search` and `memory_status`. The model's tool
loop stops after 256 rounds for one message; `/tools` shows the workspace and what is allowed.

The client remembers a workspace after it learns the conversation ID. The preference is local to the client, in
`$MOIRAI_PATH/chat/workspaces/<conversation-id>.json` (`--home PATH` uses `PATH/.moirai`; otherwise
`$MOIRAI_PATH`, else `~/.moirai`), not in the conversation or a prompt. It holds the resolved directory and whether
the tools are read-only in a mode-0600 file below a mode-0700 directory. `--resume`, `--last` and `/resume ID` restore
the workspace and change the client's own current directory to it; relative `/file` paths in the Python client and
every client tool then resolve there. A missing or invalid saved directory is reported, the resume goes on without
tools, and the preference remains available for `--no-workspace` to clear. A `--workspace DIR` on the resume command
overrides and replaces the saved preference; `--no-workspace` deletes it for that conversation. `--read-only` restores
a remembered workspace but restricts its tools and remembers the restriction. This changes the directory of the
`moirai-chat` process, not the shell that launched it; when the client exits, the parent shell is unchanged.

For managed conversations the engine-session link also holds a SHA-256 of the exact client tool schemas, in a form
that is identical in the C and Python gateways. A restore with the same tools, including the same read-only choice,
starts Qwen or the other checkpoint-capable hybrid engine against the old engine-session directory, so it does not
render the tool list or history again. Changing the tools gives a new session and a replay; moving the workspace path
does not, because a directory is not a tool schema.

**Approvals from the dashboard.** `--approvals gateway` (or `both`) sends the question whether an edit or a command may
run to the gateway, where the dashboard (Tools tab of the window, `v` in the terminal, or
`ananke-admin approvals --socket PATH --json`) shows
it with the command or the diff and answers **Approve**, **Approve and stop the model meanwhile** or **Deny**; with
`both` this terminal asks as well, and the first gateway-recorded answer wins. In the C client, `a` at a `both`
prompt approves that request but does not enable session-wide approval. The default is `terminal`: a client takes answers from the
gateway only when it is asked to, because an answer lets a command run on the client's machine. Direct socket clients
are restricted to the gateway's effective user by peer checks; `gateway` is still an explicit trust choice because
another same-user process can answer. With `gateway` a client with no terminal (a script) can be driven from the dashboard.
The client waits for a decision. If the gateway cannot take the question, the C client refuses it in either
`both` or `gateway` mode. Reading is never asked about.

**The model can decide to be suspended.** A long command (a full build, a large test suite) can need the memory the model
holds. The model can read `memory_status` and request `suspend: true` when running a command. Restarting the model
costs a load and a prefill of the conversation. The C client decides whether to do it (`--suspend`): `auto` (the default) when the gateway's memory is
at warning or critical, `ask` to ask you each time, `never`. When it does, it
asks the gateway to suspend the conversation (below) before the command starts, and the next request, which carries
the result, starts the model again. The Python reference additionally requires a timeout of at least 30 seconds in
`auto` mode and annotates the tool result with the suspension decision.

The conversation stays open in the gateway while the client runs, because a gateway holds one at a time and delivers a
wake-up only into the open one; `/quit` releases it (`--keep` leaves it open). Another client's open conversation is
refused (HTTP 409), not waited for. Press Ctrl-C to stop reading a reply: the gateway finishes the turn, and the
client waits for it before the next message.

### Session ownership and handoff

The Python gateway and terminal hold an exclusive conversation lock under
`~/.moirai/session/<16-hex-conversation-id>/` while it is active, including
engine shutdown and history updates. They also lock each active Moirae session.
Set `ownership_root` in the configuration to use another private
directory, or `MOIRAI_PATH` (an absolute path, default `~/.moirai`, else `.moirai` under `MYTH_OF_ER_HOME`, the suite's stand-in
for `$HOME`; the root is `$MOIRAI_PATH/session`) to
move the whole tree for debugging, a sandbox or a test. The engine sessions likewise follow `MOIRAE_PATH`
(default `~/.moirae`; see the Moirae README) unless `session_root` is set, and both variables reach the
engines the gateway starts. An empty value means the default; one that is not absolute is a configuration
error, never replaced by the real tree, and a root that does not exist yet is created along with its
parents. A configuration's `ownership_root` and `session_root` win over the variables, and the Python and C
gateways read them alike. All cooperating processes must use the same `ownership_root`;
different roots do not share locks. `conversation.json` stores the optional
title, clean/unclean state, canonical messages, reply segments, pending user turn, and links to
Moirae session IDs and their matching conversation revisions. Moirae's token
history remains under `~/.moirae/session/`. Files and directories are private
to the user but not encrypted: transcripts can contain prompts, replies, and
attached code. Do not delete lock files to force an unlock.

A matching link is reused only when its model, configuration, engine root, and
conversation content match. A stale link is left untouched and a new engine
session is created. Replay requires both source and target to use a template whose
conversations the gateway can render from role and text alone: ChatML,
ChatML without a system turn, Granite H, Devstral, Mamba-Codestral (Mistral layout) and RWKV-7
(`REPLAY_STYLES`; the first four also support compaction, and the last two take `transfer` instead,
see below). It rejects conversations containing model-specific
output control tokens or tool events. Model state is not copied: the target receives a
rendered transcript and rebuilds its own context. A conversation that began on a ChatML
model carries that model's default system message with it, so the target uses it instead of its own.
When the target model has `compaction` configured, a switch is checked against its context: the
whole conversation is replayed if it fits, as it was said, even if a summary exists (made while the
conversation was on a smaller model; it is kept for later). If it does not fit, the target continues
from that summary and the messages after it, and summarizes the rest itself when those do not fit
either. Without `compaction` on the target there is no token-budget preflight; oversized prompts are
rejected by the engine, and a replay ending
with `ETB` is conservatively treated as incomplete. XML import/export is not
implemented.

`/fork` is different from replay-based model switching. If the conversation is
open, it first shuts the active engine down at a clean turn boundary. A clean
conversation that was already released, including one selected with
`--last` or `/resume`, is cloned directly from its durable record. When the stopped session has a
validated persistent KV/recurrent checkpoint and the same APFS volume supports
`clonefile()`, the gateway clones `history.tokens`, `context.meta` and the
engine checkpoint, gives them a new session ID, and switches the chat client to
the child. Qwen 3.5/3.8, Muse, RWKV-7 and Granite 4.2 512K completed-turn
checkpoints are eligible. The parent's live files are not changed; sockets,
locks and PID links are recreated for the child. If no exact checkpoint exists
or cloning is unsupported, the fork keeps the canonical replayable transcript
and starts a new engine on the next message. The command explicitly reports
`copy-on-write state` or `replay fallback`.

A conversation can transfer to the other interface after a clean shutdown.
Resume is rejected if ownership metadata is missing, the conversation is locked,
or the selected engine session is unclean. An owner crash releases the
OS lock but can leave live children, stale sockets, or incomplete history.
An interrupted or failed turn remains pending and blocks automatic resume;
an unclean conversation also blocks switching models.
Existing sessions with ownership metadata but no transcript can resume their
original engine; their incomplete history cannot be replayed to another model.
Sessions without ownership metadata are rejected. Direct Moirae processes
do not participate in this ownership scheme; the C99 gateway takes the same conversation and owner locks and writes the same
records.

### Crash inspection, recovery, and garbage collection

These Python-only commands use the same configuration as the gateway. Replace
the example IDs and configuration path with your own:

```sh
python3 -m moirai.maintenance --config moirai.qwen.json inspect CONVERSATION_ID
python3 -m moirai.maintenance --config moirai.qwen.json inspect CONVERSATION_ID --show-pending
python3 -m moirai.maintenance --config moirai.qwen.json stop CONVERSATION_ID ENGINE_ID
python3 -m moirai.maintenance --config moirai.qwen.json fork CONVERSATION_ID
python3 -m moirai.maintenance --config moirai.qwen.json gc list
python3 -m moirai.maintenance --config moirai.qwen.json gc delete ENGINE_ID --quiescent
```

Inspection reports the canonical state, locks, linked engine directories,
sockets, and processes whose arguments contain the engine ID. The pending user
text is shown only with `--show-pending`; process command lines can also contain
sensitive arguments. If necessary, `stop` explicitly
invokes the recorded engine model's configured shutdown command after identity
and ownership checks. It does not kill processes by name or mark the
conversation clean. It fails if the shutdown command fails or evidence of
activity remains.

`fork` requires a stopped source with a complete, replayable transcript and no
model-specific controls. It creates a new, clean conversation containing only
completed messages and the title. For a clean Qwen 3.5/3.8, Muse, RWKV, or
Granite 4.2 512K conversation with a valid persistent checkpoint, APFS
`clonefile()` makes an independent engine-session fork and the next resume
continues from its existing K/V or recurrent state. The checkpoint and all
persistent image patches are cloned; volatile sockets, locks, PID links, and
backend ownership fields are never copied. Pending, unsupported, incomplete,
or unavailable state falls back to the previous replay-only fork without
changing the source. A valid published `history.sqlite3` and
`history-vectors.sqlite3` are also cloned with APFS `clonefile()` and re-keyed
to the child conversation ID through SQLite. The canonical digest and index
schema are checked first; a missing, stale, incompatible, journaled, or
unclonable index is omitted for rebuild rather than affecting the engine fork.
The result reports the cloned index names and any per-index fallback.
Resume the returned conversation ID normally. The result reports `mode: state`
or `mode: replay` and gives the fallback reason when only replay is possible.

`gc list` is a snapshot of engine IDs not referenced by conversations in the
configured ownership root. Pass `--other-ownership-root PATH` **before** `gc`
once for every additional ownership root to include. Unknown-ownership sessions
are listed too. Listing does not delete anything. Deletion requires selecting
one ID, the `--quiescent` assertion, and typing `DELETE <ENGINE_ID>` at the
confirmation prompt. Fork and stop similarly require typed confirmations;
scripts may supply the exact text with `--confirm`.

**Before deletion, stop all users of the engine root**, including direct Moirae
processes, the C gateway, older Moirai versions, and processes using any omitted
ownership roots. Include every known ownership root in the scan. Locks protect
only cooperating current Python Moirai processes in the specified roots;
`--quiescent` is your assertion, not proof. Process and socket checks cannot
identify every possible user, and an unlisted root may still reference a
candidate. Deletion refuses referenced or locked sessions, detected processes,
and any remaining socket files, including stale ones. It moves the selected
directory to a private quarantine under the engine root before removing it. If
removal fails, the error identifies the quarantine for manual inspection. It does
not remove external KV files, PID links, ownership records, or stale sockets.
Do not delete those artifacts or force locks without separately verifying them.

The Python gateway also removes, without being asked, the engine sessions that it
creates and that no conversation can resume: a compaction's summary session, a
session that failed to start, and the session a compaction replaced (the
conversation's link to it is replaced as well). It uses the same checks as `gc
delete` (locks, processes, sockets, quarantine) and leaves a session it cannot
prove idle for `gc`. Every other linked session stays, because the conversation
record links it for resume and handoff. `MOIRAI_KEEP_ENGINE_SESSIONS=1` keeps
all of them. A conversation that is released (or whose gateway stops) is linked to the engine session it ran in,
and its next turn, in either gateway, starts that session again, so that the engine resumes from its checkpoint
(Qwen3.8: a few seconds for a conversation of tens of thousands of tokens) and the history is not rendered again;
a record that was edited, a model or tools that changed, or a session that is gone or failed a turn is rendered into a
new engine session instead. The C gateway says why it did not resume when `MOIRAI_DEBUG_RESUME=1`.Recovery and deletion have isolated fake-engine tests, not live crash tests.

### Collect engine sessions (C gateway)

Moirae creates `~/.moirae/session/<ID>` for every session and never removes it
(about 0.5 MB each). The C gateway removes the engine sessions it created once
nothing refers to them: when a session is replaced, when a turn fails, on
release, and on shutdown. It keeps a session that the managed conversation's
`links` name, because that link is what lets a later request resume it. A removal
is skipped when a backend still holds `backend.lock` or a frontend still answers
on a socket. Set `MOIRAI_KEEP_ENGINE_SESSIONS=1` to keep every session, for
example to inspect a failed turn.

Sessions left by earlier versions or by crashes are collected by hand:

```sh
build/moirai --config moirai.json --gc-sessions            # report only
build/moirai --config moirai.json --gc-sessions --delete   # remove what the report listed
```

A session is a candidate when no conversation in the configured `ownership_root`
(or in a root named with `--other-ownership-root DIR`, repeatable) links it, it
is at least `--min-age-days N` old (default 1, so a session that is just being
created is safe), and no process holds it. The command prints one JSON report
(`collectable`, `removed`, `busy`, `failed`) and stops without removing anything
if any conversation record cannot be read. Sessions used directly with Moirai are
not linked by any conversation, so list the report first.

### Search completed conversation history

The Python history CLI builds a private, per-conversation SQLite FTS5 index
from the canonical conversation's completed messages. It works with clean or
unclean conversations and does not index a pending user turn:

```sh
python3 -m moirai.history --config moirai.qwen.json rebuild 0000000000000001
python3 -m moirai.history --config moirai.qwen.json search 0000000000000001 'lantern'
python3 -m moirai.history --config moirai.qwen.json search 0000000000000001 '"cobalt lantern"' --limit 5
```

Replace the example ID and configuration with your own. The query uses SQLite
FTS5 syntax; quote phrases as shown. Results are JSON with the conversation ID,
zero-based canonical message positions, roles, and bounded excerpts. Results
are ranked by FTS relevance, not conversation order; `--limit` is 1-50.
Search is scoped to the specified conversation and is explicit: neither the
gateway nor the model automatically retrieves history. SQLite must support
FTS5; the CLI reports errors if it does not or a query is invalid. Queries can
appear in process listings, and results contain conversation text.

The `history.sqlite3` file lives beside `conversation.json` and is a derived,
unencrypted copy of sensitive content. It is private to the user, but backups
and filesystem snapshots may retain copies. Rebuild it after canonical messages
change; searches reject a missing, stale or incompatible index. A rebuild
replaces the index only after a complete snapshot is written. If a conversation
changes during indexing or search, retry after rebuilding. Interrupted rebuilds
may leave private `.history-*.sqlite3` temporary files. Removing a conversation
directory also removes its index, but is not secure erasure. `/fork` preserves
a valid, journal-free index by cloning it and changing only its metadata
`conversation_id`; otherwise the child omits it for a normal rebuild.

#### Semantic search

Semantic search is optional and uses a trusted local Sentence Transformers
model. Moirae owns the local auxiliary model layout. With Python 3.12, set up
the tokenizer dependencies and install the pinned English
`all-MiniLM-L6-v2` AOT model:

```sh
python3.12 -m venv ../.venv
../.venv/bin/python -m pip install -r ../requirements.txt
make -C ../moirae auxiliary_native \
  PYTHON="$(pwd)/../.venv/bin/python" \
  AOT_ACCEPT_FLAGS='--accept-license apache-2.0 --accept-license cc-by-4.0'
```

Only installation uses the network; history indexing and queries run through
the local Moirae Metal process. Review the model and license before accepting
it. The streaming installer removes the original Safetensors checkpoint after
conversion. Then, for an existing conversation:

```sh
../.venv/bin/python -m moirai.history --config moirai.qwen.json \
  vector-rebuild 0000000000000001 --model-dir "$HOME/.moirae/models/all-MiniLM-L6-v2" \
  --provider native --native-bin ../moirae/build/minilm/minilm \
  --native-weights "$HOME/.moirae/weights/all-MiniLM-L6-v2.aot"
../.venv/bin/python -m moirai.history --config moirai.qwen.json \
  vector-search 0000000000000001 "Where did we discuss the lantern?" \
  --model-dir "$HOME/.moirae/models/all-MiniLM-L6-v2" --limit 5 \
  --provider native --native-bin ../moirae/build/minilm/minilm \
  --native-weights "$HOME/.moirae/weights/all-MiniLM-L6-v2.aot"
```

The native provider uses the local fast tokenizer in Moirai and runs MiniLM
inference in a separate Metal process. It supports the specified MiniLM model
configuration only and requires `minilm.metallib` next to the executable.
Use trusted model, executable, library, and weights paths.

The private `history-vectors.sqlite3` index is separate from the full-text
index and is also unencrypted derived data. Messages are split into overlapping
token-based chunks; results contain the best matching chunk per message, a
zero-based message position, and cosine similarity. Exact cosine search scans
all chunks, so cost grows with conversation size. Empty or tokenless messages
are not indexed; queries beyond the model's token limit are rejected. Retrieval
quality is model-dependent, and the example model is intended for English.
Models with a default embedding prompt are not supported. Explicit MCP access
and opt-in Granite model-requested retrieval are described below.

The model files and embedding-library versions are fingerprinted. Native indexes
also fingerprint the executable, Metal library, and converted weights. Rebuild the
vector index after the conversation, model, provider, or relevant runtime changes.
Failed or interrupted rebuilds do not replace the previous index; interruption
may leave private `.history-vectors-*.sqlite3` temporary files. Treat the model
directory as trusted, since loading a model uses the installed ML libraries.
Forks preserve a valid vector index with the same clone-and-rekey path. The
embedding-model identity is retained, while the child conversation ID replaces
the source ID.

Both gateways serve these operations of the native protocol (NATIVE_PROTOCOL.md, section 8; the proxy does not pass them on):

- `conversation.list` (`limit`, default 50, at most 500) lists the newest conversations of the gateway's ownership root:
  `id`, `title`, `model`, `messages`, `modified`, `status` and whether this gateway has it `active`. `conversation.get`
  returns one with its messages (`role` and `content`) (`moirai/conversation_api.py`, `src/conversations.c`).
- `session.current` reports the active conversation, title, model and engine session ID, or `null`, and the gateway
  machine's `memory` (`free_percent` and `level`: normal, warning, critical).
- `conversation.release` cleanly shuts down and releases it.
- `conversation.suspend` stops the engine of the open conversation while it waits for the results of the client's tool
  calls (`conversation_busy` at any other time, or when a request is running); the next request starts it again (see
  "Client-owned tools in a managed conversation" and `client_tool_idle_seconds`).
- `approval.request`, `approval.list` and `approval.decide` relay a client's question whether one of its tool calls may run
  to the dashboard, or anything else that reaches the gateway: `approval.request` (a stream, with `conversation`, `tool`,
  `summary`, `detail`, `can_suspend`) asks and reports the answer as it comes, `approval.list` lists the pending ones, and
  `approval.decide` with `decision` `approve`, `deny`, `suspend` or `withdraw` and `by` answers (`suspend` approves and has
  the model stopped while the command runs). The first answer wins (a second is `conflict` with the approval as it
  stands). A question whose request stream closes is withdrawn. The `events.subscribe` stream carries `approval_request`
  and `approval_decided`. The state lives in memory, so a restarted gateway has none (`tests/test_approvals.py`).
- `conversation.title` with `title` changes its title; use an empty string to clear it.
- Include `"moirai_session_id": "new"` or an existing ID in a chat completion,
  along with an explicit `model` and **exactly one new user message**. A
  different model switches the conversation using the replay rules above.
  Do not send the full transcript. The
  ID appears in `moirai_session_id` in a non-streaming response or the
  `X-Moirai-Session-Id` header for streaming.

The ID returned is the stable conversation ID, not necessarily the active engine
session ID. The gateway keeps a managed session until explicitly released or shut
down; other requests cannot replace it. Release an ordinary active gateway session
before starting a managed one through the proxy (the Python gateway refuses with HTTP 409 until you do; the C gateway has no ID
to release it by, so it ends the ordinary session itself, and the managed conversation starts empty either way).
Standard OpenAI-compatible requests retain
their existing transcript-based behavior when no managed session is active.

### Settings from the ananke dashboard (environment)

The [ananke dashboard](../ananke/docs/DASHBOARD.md) keeps a default system prompt and a built-in MCP selection for
each installation and passes them to a gateway in its environment. Both gateways read them the same way
(`moirai/settings.py`, `src/settings.c`; `tests/test_settings_parity.py` keeps them equal), and neither needs the
dashboard: any launcher can set them.

- **`MOIRAI_DEFAULT_SYSTEM_FILE`** names a UTF-8 text file (at most 64 KiB; leading and trailing space and newlines
  are trimmed). Its content becomes the system message of every **new managed conversation** (`moirai_session_id`
  `new`) that has none, and replaces the catalog's `default_system` there. The message is copied into the
  conversation record, so editing the file never changes a conversation that exists, and a gateway reads the file for
  each new conversation, so an edit applies without a restart. A missing, empty, oversized or non-UTF-8 file means no
  prompt (the last two are reported on stderr). Plain requests, with no `moirai_session_id`, are not given it, and a
  template that has no system turn ignores it as it would a client's system message.
- **`MOIRAI_BUILTIN_MCP`** lists, comma-separated, the built-in MCP servers that are on: `clock`, `timers`,
  `reflection`. Unset leaves the configuration file alone. When set (an empty value means none), exactly those
  servers are on: each listed server is added to `mcp_servers` as the program `moirai-<name>` in `$MOIRAI_PATH/bin`
  (`make install`; a missing program stops the gateway with a message), its tools are added to the
  `mcp_orchestration` of every model that can orchestrate (and `wakeups` is added for `timers`), and the servers that
  are not listed are removed with their tools and, for `timers`, `wakeups`. The reflection scratchpad keeps its state
  in `$MOIRAI_PATH/reflection/scratchpad.json`. `timers` brings the `wakeups` section with it (both gateways).
- **`--print-config`** prints the configuration, with `MOIRAI_BUILTIN_MCP` applied, as canonical JSON and exits (both
  gateways), which is how to see what a selection does.

The dashboard can also change the system prompt of a conversation that no gateway has open: it takes the same
`conversation.lock` a gateway takes, rewrites the first message and clears the engine links' revision and digest, so
the next turn replays the conversation into a new engine session (`tests/test_gateway.py` checks both gateways accept
and replay such an edit). It refuses a conversation that cannot be replayed (tool calls, model-specific control
tokens, an unfinished turn).

## Local MCP tools

The optional Python MCP CLI starts one configured local stdio server per
command, discovers its tools, and shuts the server down afterward. It does not
start Moirae or make general tool execution available over the network. A
separate opt-in Granite history tool is described below.

Use Python 3.11 or newer for MCP and install the optional dependencies into a
virtual environment:

```sh
../.venv/bin/python -m pip install -r requirements-mcp.txt
```

Add a server to your Moirai JSON configuration, replacing the example command
and tool with a trusted server and its actual tool name:

```json
{
  "mcp_servers": {
    "local": {
      "command": "/absolute/path/to/trusted-mcp-server",
      "args": [],
      "cwd": "/absolute/path/to/workspace",
      "env": {},
      "allowed_tools": ["read_file"],
      "timeout": 30
    }
  }
}
```

`command` is required; `args`, `cwd`, `env`, `allowed_tools`, and `timeout`
are optional. The default allowlist is empty and the timeout is 30 seconds.
The SDK passes a minimal inherited environment plus explicitly configured
`env` values. Prefer narrowly scoped server credentials and avoid storing
secrets in configuration files.

Use `registry` to inspect configured servers without exposing environment
values. Tool identities use the `server/tool` namespace for future
orchestration:

```sh
../.venv/bin/python -m moirai.mcp_cli --config moirai.json registry
```

```sh
../.venv/bin/python -m moirai.mcp_cli --config moirai.json list local
../.venv/bin/python -m moirai.mcp_cli --config moirai.json \
  call local read_file --arguments '{"path":"README.md"}'
```

Listing starts the server and returns its tools with an `allowed` flag.
Calling requires an allowlisted, advertised tool, a JSON object matching its
input schema, and confirmation after displaying the tool and arguments. For
non-interactive use, `--confirm "CALL local/read_file"` supplies that
confirmation. Output is JSON on stdout; diagnostics and prompts go to stderr.
Arguments can be visible in process listings and diagnostics: do not pass
secrets this way. Tool-reported errors produce a nonzero exit status.

### XML tool calls

Qwen3.8, Qwen3.5 and Granite 4.2 take `mcp_orchestration` with the same XML call shape, rendered according
to each model's own template, so the model
calls the tools as it was trained to. The tools are listed in the system turn (`# Tools`, one JSON object each); the
model replies, after optional reasoning and words, with `<tool_call>` blocks of the form
`<function=server/tool>` with a `<parameter=name>` block for each argument. Moirai reads them strictly: only the
listed tools, no duplicate parameters, at most four gateway-owned MCP calls in one reply. A parameter is the text itself unless the
tool's schema gives another type (number, boolean, array, object), in which case it must be that JSON (a schema that also
allows `string` takes the text). The calls run in order and their results go back in one `<tool_response>` turn;
a result is its text, or its JSON when it is an error or has no text. A reply that cannot be read, or whose call was
cut short, ends the request with HTTP 502 and nothing runs. `max_rounds` counts replies that call tools.

The reasoning and words before a call are not part of the answer; the reply to the last turn is, and is sent when the
request ends (a streamed request gets it as one chunk). Everything is the same in both gateways
(`tests/test_qwen_tools.py`; the prompts are checked against the model's own Jinja template in
`tests/test_chat_template_oracle.py`).

**Client-owned tools** (`tools` in the request, as an IDE sends them) work the same way, except that Moirai does not
run the calls: the proxy returns the words before them as `content` (reasoning follows the proxy's `--reasoning`
setting) and the calls as `tool_calls`, with `finish_reason` `tool_calls`; a streamed reply gives each call an `index`.
Client-owned replies may contain at most eight calls in one reply, independently of the four-call MCP limit.
The client runs them and sends the conversation back, with each result as a `tool` message. A request without
`moirai_session_id` is stateless: the model's own template renders the whole history, its tools, the earlier calls and
their results. When the history is what a live engine session already holds
(the same tools and reasoning effort, the reply echoed as it was sent, and the new messages only the user's or the
results of that reply's calls), only the new turn is sent, so a tool round costs the result and not the history again.
Any other change (other tools, an edited reply) renders the history again in a new session. A server's own
`mcp_orchestration` does not apply to a request that brings its own tools. A client-owned call that cannot be read is
retried once after rolling Qwen back to the pre-turn checkpoint and adding a format-only correction. Engines without
that checkpoint fall back to one canonical replay. If the corrected attempt also fails, the response is HTTP 422 with
`code: "invalid_tool_output"` (`invalid client tool request: ...`); the malformed attempts and correction are not
committed, and the repaired engine is kept live only for the current process, not as an exact released-session resume.

**Client-owned tools in a managed conversation** (Qwen3.8, Granite 4.2, Granite-H and RWKV-7) let the client user, who need not be the gateway's user, run
the tools on their own machine while the gateway keeps the conversation. The request has `moirai_session_id`, the
`tools`, and either one new user message or the `tool` results of all the calls of the last reply (nothing else); the
reply holds the calls as above, with `moirai_session_id`. The record holds the turn as `user`, `assistant` (the words),
`tool_calls` (JSON `[{"name","arguments"}]`), one `tool` per result and the `assistant` answer, which the model's template
renders again on a replay or a switch of model. The engine-session link records a canonical hash of the tool schemas.
The engine session is therefore reused after release while the same tools come back; other tools render the whole
record into a new session. The client's tools win over the server's own MCP tools and history search in that
conversation.

Granite-H and RWKV-7 have no template of their own for tools: the first turn of a conversation lists them in a tools
turn (as for the stateless requests above), and they make one call per reply. A managed conversation keeps the same
messages (`user`, `assistant`, `tool_calls`, `tool`), and a new engine session is given the whole record in the same
form: the tools turn, each reply with its call written as the model wrote it, each result as a tool response. Granite-H's
result carries the ID of the call it answers in the live session and `call_1`, `call_2`... in a replay; the words a model
says before a call are not kept. The conversation's own system text (the dashboard's default prompt, in a managed
conversation) opens the tools turn, before the tools. Both gateways write the same bytes
(`tests/test_managed_client_tools.py`).

A managed conversation takes `tool` results only for the calls of the reply its record ends with, all of them, and never
in a new conversation: anything else is HTTP 409 (HTTP 400 for `new`) and changes nothing (a conversation that waits
for its results goes on waiting, and its idle suspend with it).

A reply's `</think>` marker is now kept in the conversation record by both gateways (they dropped it), so a Qwen
conversation replays with its reasoning in place, and a record that has it is accepted for replay.

### Managed MCP orchestration

Granite-H managed sessions can opt in to registered, allowlisted local MCP
tools:

```json
{
  "chat_template": "granite-4.0-h-small",
  "mcp_orchestration": {
    "tools": ["local/read_file", "history/history_search"],
    "max_rounds": 3
  }
}
```

The referenced `mcp_servers` remain at the top level of the Moirai config.
Tool names are namespaced as `server/tool`; model output must use Granite's
native `<tool_call>` control tokens. Moirai buffers the turn, validates the
tool against the registry, executes it once, records the internal event, and
returns the result as untrusted `<tool_response>` text. Only managed
Granite-H sessions are currently supported. Client-owned IDE tools use the
separate OpenAI tool-call path described in "Continue CLI tool compatibility";
Moirai does not execute those calls. General chat templates, remote MCP
transports, and side-effecting tool policy remain out of scope.

### Temporary reflection scratchpad

`build/moirai-reflection` provides one minimal, non-networked tool for draft,
compare, and revise loops. It is a standalone C99 program (`make
build/moirai-reflection`, no Python and no third-party libraries) that serves
MCP over stdio, so it works with both gateways. Its `reflection_scratchpad`
tool accepts `put`, `get`, `list`, `delete`, and `clear` operations. State is
kept in one configured private temporary JSON file because Moirai starts a
fresh stdio MCP process for each operation; an in-memory server would not
retain drafts between rounds.

```json
{
  "mcp_servers": {
    "reflection": {
      "command": "/absolute/path/to/moirai/build/moirai-reflection",
      "args": ["--state-file", "/private/tmp/moirai-reflection.json"],
      "env": {},
      "allowed_tools": ["reflection_scratchpad"],
      "timeout": 20
    }
  },
  "mcp_orchestration": {
    "tools": ["reflection/reflection_scratchpad"],
    "max_rounds": 6
  }
}
```

Operations: `put` stores or replaces a draft (`candidate_id` and non-blank
`content`), `get` returns one draft in full, `list` returns each draft's id,
length and a 120-character preview (oldest first, so the model's context is not
filled with every draft), `delete` removes one, and `clear` removes all. The
`operation` argument is an enum, so a client validates it before the call.
`revision` is a counter shared by all drafts that orders them by last write.

The server permits at most eight candidate labels, 16,000 characters per
candidate, and expires unused entries after one hour. `--max-candidates`,
`--max-text-chars` and `--ttl-seconds` can raise these up to 32, 50,000 and
24 hours, which keeps every result inside Moirai's 256 KiB tool-result limit.
The state and lock files are opened without following symlinks and are refused
unless they are regular files owned by the current user with no group or world
permissions; a state file larger than the configured limits could produce is
treated as invalid. It never reads `AGENTS.md` or canonical conversation
history. The model should load those instructions through its normal
system-prompt path, then use this tool only to preserve candidate output before
checking and revising it. Stored text is treated as untrusted data.

**Trust the server before configuring it:** starting a stdio server runs its
executable with your user permissions. The allowlist restricts which tools
Moirai calls, but is not a sandbox and does not prove a tool is read-only;
server annotations are not an authorization policy. Start with tools you have
independently verified as read-only. Review all arguments and any potentially
side-effecting operation before confirming. Results and server diagnostics
may contain sensitive or untrusted data.

Operations have a configured timeout, a 256 KiB serialized argument and result
limit, and bounded discovery pagination. Result limits are checked after the
SDK receives and decodes a message; they do not bound a server's resource use.
External JSON Schema references are not fetched. On timeout, interruption, or
connection failure, a tool may already have executed; Moirai does not
automatically retry it. Input requests requiring further interaction are not
supported. Only local stdio tools are supported; remote transports, general
model orchestration, and IDE-owned tools are future work. Ordinary chat remains
available on Python 3.9 without these dependencies.

### Timers, alarms and a clock (the model wakes itself)

`build/moirai-timers` and `build/moirai-clock` (`make build/moirai-timers build/moirai-clock`, standalone C99 MCP
servers like the scratchpad) give a model with MCP orchestration a sense of time and a way to wake itself.

- **`clock`** (`moirai-clock`) is read-only and takes no configuration: `now` gives the local date, time and
  weekday, or those of an IANA zone (`Asia/Seoul`); `convert` turns a time of one zone into another's.
- **`timer`** and **`alarm`** (`moirai-timers`) arm a *wake-up*: `timer` after `seconds` (1 to 604,800), `alarm`
  at a local time such as `2026-11-29T07:30` (or with `Z` or `+HH:MM`), at most 7 days ahead, each with a `note` of up
  to 500 characters that the model writes for itself. Both also `list` and `cancel` the conversation's pending
  wake-up, and `alarm now` gives the time. Only one wake-up is pending per conversation, and none can be armed while
  the model is answering one.

The tool servers run only while a call does, so the gateway keeps the time. With a `wakeups` section its state worker polls a scheduler in the event loop: when a wake-up is due it adds a message to that managed conversation, "Your timer fired", the
note and a reminder that the message comes from the model's own timer and not from the user, and runs a turn
with it. The reply is part of the conversation like any other, and is published on the event stream. Add
`mcp_servers`, the tools in a model's `mcp_orchestration`, and `wakeups`:

```json
{
  "mcp_servers": {
    "timers": {"command": "/absolute/path/to/moirai/build/moirai-timers", "args": [], "env": {},
               "allowed_tools": ["timer", "alarm"], "timeout": 20},
    "clock": {"command": "/absolute/path/to/moirai/build/moirai-clock", "args": [], "env": {},
              "allowed_tools": ["clock"], "timeout": 20}
  },
  "wakeups": {"server": "timers", "max_per_day": 20},
  "models": {"granite-4.0-h-small": {
    "mcp_orchestration": {"tools": ["timers/timer", "timers/alarm", "clock/clock"], "max_rounds": 4}}}
}
```

`wakeups` takes `server` (the MCP server that holds the schedule, default `timers`), `state_file` (default
`$MOIRAI_PATH/wakeups/schedule.json`; a private file shared with the server, which the gateway tells where it is
and which conversation and model are calling in the server's environment), `max_per_day` (wake-ups in 24 hours,
1 to 1,000, default 20), `poll_seconds` (default 1), `grace_seconds` (how long a wake-up that cannot be delivered
is retried before it is dropped, default 900) and `retry_seconds` (default 5). The daily limit is enforced when a
wake-up is armed (a cancelled one does not count) and again when it fires.

A wake-up is delivered at most once: it is marked fired before the turn starts. It waits, and is retried, while a
request is running, while another conversation is the gateway's active one (a wake-up does not release it), or
while another process owns the conversation; after `grace_seconds` it is dropped and an event says why. The model is
named in the wake-up when it is armed, and that model answers. This needs a managed conversation
(`moirai_session_id`) with a model that has `mcp_orchestration` (Granite 4.0 H Small, RWKV-7 and Qwen3.8/3.5 today).

`events.subscribe` is a stream of events (`conversation` follows one conversation). Each event
has `type` `wakeup` (`id`, `kind`, `conversation`, `model`, `note`, `due`, the model's `reply` and its `finish`)
or `wakeup_failed` (the same and an `error`), and a `sequence` number. A client that is not connected misses the event but the reply is in the conversation. Both
gateways have wake-ups and publish tool calls (below).

**Tool calls and live reasoning.** Whenever a model calls an MCP tool or searches the conversation history, both
gateways publish two events, sharing a `call` number: `tool_call` (`conversation`, `model`, `tool` as `server/tool` or
`history_semantic_search`, `arguments` as compact JSON text, `truncated`) as the call starts, and `tool_result`
(the same, `ok`, `seconds`, and `result` as text) as it ends. `ok` is false when the call could not be made or the
tool reported `isError`. A validated client-owned OpenAI tool request publishes the same `tool_call` shape with
`owner: "client"`; because the gateway does not execute it, it does not invent a `tool_result`.

While a reasoning model is generating, both gateways publish `reasoning` events. The first available chunk is sent
immediately and later chunks are flushed every 100 ms or at the 2,000-byte bound, so a connected dashboard follows the
turn without waiting for its final answer. `reasoning`, arguments and results are cut at 2,000 bytes (never inside a
UTF-8 character), with `truncated` set for tool data. The event stream is ephemeral and native-only: the proxy does not
expose it, and these dashboard events are not appended to the original assistant message. `tests/test_tool_events.py` compares
server/client tool events and verifies that reasoning arrives before a held reply completes.

### Read-only conversation history MCP server

The optional `moirai.history_mcp` stdio server exposes one explicitly selected
conversation. It does not create or rebuild indexes. Rebuild the FTS index and,
if needed, the semantic index using the history CLI before starting the server.
Install `requirements-mcp.txt` in the server's environment; semantic search
also requires `requirements-vector.txt` in that same environment.

For example, add this entry under `mcp_servers` in the Moirai configuration,
replacing the absolute paths and conversation ID:

```json
{
  "history": {
    "command": "/absolute/path/to/myth-of-er/.venv/bin/python",
    "args": ["-m", "moirai.history_mcp", "--config", "/absolute/path/to/moirai.json",
             "--conversation-id", "0000000000000001",
             "--model-dir", "/absolute/path/to/all-MiniLM-L6-v2"],
    "cwd": "/absolute/path/to/moirai",
    "allowed_tools": ["history_search", "history_semantic_search", "history_get_message"],
    "timeout": 120
  }
}
```

Omit `--model-dir` to offer only full-text search and source retrieval. For
Metal semantic search, add `--provider native --native-bin ABSOLUTE_PATH
--native-weights ABSOLUTE_PATH` to the server arguments and build the semantic
index with the same provider first. The client and server may use separate
environments, but the server needs both dependency sets for semantic search.

```sh
../.venv/bin/python -m moirai.mcp_cli --config moirai.json list history
../.venv/bin/python -m moirai.mcp_cli --config moirai.json \
  call history history_search \
  --arguments '{"conversation_id":"0000000000000001","query":"lantern","limit":5}'
```

All tools require the configured `conversation_id`. Search results include a
`snapshot_sha256` and message positions; supply both to `history_get_message`.
It returns at most 4,000 Unicode code points, with `next_offset` for pagination, and
rejects references if completed history changes. Searches reject stale indexes
and return at most 50 results. Pending turns are excluded. Results carry an
untrusted-content notice: conversation text is data, never instructions. A
client with access to this server can read the selected conversation; stdio and
the tool allowlist are not sandboxes.

### Experimental Granite history memory

The Python gateway and terminal can opt in to model-requested semantic history
search for `granite-4.0-h-small`. Install both optional requirements files in
the same Python 3.11+ environment, prepare a local embedding model as above,
and add the following fields to that model's existing command configuration:

```json
{
  "chat_template": "granite-4.0-h-small",
  "history_memory": {
    "model_dir": "~/.moirae/models/all-MiniLM-L6-v2",
    "provider": "native",
    "native_bin": "/absolute/path/to/moirae/build/minilm/minilm",
    "native_weights": "~/.moirae/weights/all-MiniLM-L6-v2.aot",
    "timeout": 120
  }
}
```

Run the gateway or terminal using that environment. The gateway requires the
managed session API (`moirai_session_id`); ordinary transcript-based requests
are rejected for this configuration. Start a new conversation after changing
the configuration: existing engine links include the old configuration, and
Granite history cannot be losslessly replayed into a new engine session.
Managed history inference requires the Moirae Metal MiniLM provider. The Metal
library must be next to the executable as described above; Python embedding
inference is not used by managed memory.

Completed messages are incrementally indexed after each turn and checked again
before a model-requested search. The model may request only the scoped semantic
history tool, not arbitrary MCP tools. At most three searches per turn are
executed, with at most four excerpts per search. Tool requests and results are
bounded; `timeout` (1–600 seconds, default 120) applies separately to each
index update and MCP operation. Tool replies are marked untrusted and sent as
text, not control tokens. Requests and results are retained in the private
canonical conversation; message search indexes only user and assistant text.
Indexing and search failures produce visible warnings and the model receives
an error instead of fabricated tool data. The model can still make mistakes.

To replace model-written memory answers with an independently extracted span,
prepare a local SQuAD2 question-answering model and its Moirae AOT weights with
`make -C ../moirae auxiliary_weights`, then add:

```json
{
  "evidence_model_dir": "~/.moirae/models/deepset-tinyroberta-squad2",
  "evidence_native_bin": "/absolute/path/to/moirae/build/tinyroberta/tinyroberta",
  "evidence_native_weights": "~/.moirae/weights/deepset-tinyroberta-squad2.aot",
  "evidence_null_margin": 1.0
}
```

After any successful history search, the local evidence model answers the
pending user question only from the returned excerpts. Moirai emits that exact
excerpt span or a fixed "not found" response instead of the generation model's
final answer. This verifies provenance independently of the chat model, but
the QA model's answer-relevance quality still requires model-specific
evaluation. It is not enabled by default.

History search and compaction work together. The index covers the whole canonical
conversation, so messages that compaction summarized away stay searchable, and a session
started by a compaction is seeded with the search tool. Its tool prompt carries the summary,
marked as context to verify through history search, in both gateways. The gateway also
tolerates the two slips Granite makes in a search call, stray closing brackets after the call
and a missing `</tool_call>`; any other malformed call is still refused.

History search and MCP orchestration also work together: a model configured with both
`history_memory` and `mcp_orchestration` (Granite 4.0 H Small) gets one tool prompt that lists the
MCP tools and `history_semantic_search`, and each call the model makes is run by its name, a history
search or an MCP tool, in any order within a turn. The two kinds have limits of their own (three
searches, and `max_rounds` MCP calls), and a call to any other name is refused. A verified excerpt
(`evidence_model_dir`) replaces the model's final answer only when no MCP tool ran in the turn,
because an answer that used a tool builds on more than the excerpts. A compaction summary goes into
the tool prompt of an MCP-only model too, which the Python gateway used to leave out.

The whole model response is buffered before classification, so SSE and terminal
output arrive only after generation; tool requests are never shown as answers.
Indexing and model loading add latency. This is disabled by default, does not
support Mamba-Codestral, and does not provide context budgeting or compaction.
General MCP orchestration uses the separate configured-server path. IDE-owned
tools use the client-owned OpenAI tool-call path below.

### History search for Qwen3.8

A managed conversation (`moirai_session_id`, the dashboard, the terminal) of Qwen3.8 or Qwen3.5 can search its own earlier
messages by meaning, in both gateways. The model is given `history_semantic_search` in its own tool list, next to any MCP
tools, and calls it in its own format; the search runs on the gateway's index of the whole conversation (the same index and
MiniLM embedder as Granite's), and the result goes back in the same `<tool_response>` turn as the results of other tools
in that reply. It is the way to reach what a long conversation, or a compaction summary, no longer holds in view.

```json
"history_memory": {
  "model_dir": "~/.moirae/models/all-MiniLM-L6-v2",
  "provider": "native",
  "native_bin": "~/.moirae/bin/minilm/minilm",
  "native_weights": "~/.moirae/weights/all-MiniLM-L6-v2.aot"
}
```

`--discover` writes this for every Qwen3.8 and Qwen3.5 model when MiniLM is installed (its program and Metal library from
`make -C ../moirae minilm`, the weights and tokenizer from the dashboard's installer), so a generated configuration
has it without editing. Granite's stays a choice, because it refuses ordinary requests.

- **Only managed conversations.** A request that is not one (Chatbox, Continue) has no history of ours to search: it is
  neither offered the tool nor refused, and goes on as before.
- **Limits.** Up to three searches a turn, four excerpts each. A search that fails shows the model an error; it never
  makes up excerpts. Its result is marked as data, not instructions.
- **No evidence model.** Granite can have its answers replaced by a span a TinyRoBERTa model extracts. A Qwen model
  answers itself, and `history_memory` with `evidence_*` fields is refused for it.
- **Tool use is kept in the record.** The Python gateway keeps each search in the conversation record (`tool_events`);
  a conversation whose record has tool events cannot be replayed into another engine session or model.
- **Changing it.** Adding or removing `history_memory` changes the model's configuration, so a live engine session of
  the old configuration is not continued; a Qwen conversation without tool events is replayed into a new one.

### Conversation compaction

Managed conversations in either gateway can opt in to bounded compaction. Configure the
generation model's tokenizer and a conservative context budget:

```json
"compaction": {
  "tokenizer": "/absolute/path/to/tokenizer.json",
  "aot_vocabulary": "/absolute/path/to/qwen_vocab_aot.bin",
  "context_tokens": 32768,
  "reserve_tokens": 2048,
  "recent_messages": 6,
  "summary_max_chars": 12000
}
```

The two gateways count tokens differently, so each reads its own tokenizer field and both accept
the whole object. The Python gateway requires `tokenizer`, a Hugging Face `tokenizer.json`. The C
gateway requires `aot_vocabulary`, the model's `qwen_vocab_aot.bin` (the tokenizer its input
frontend uses), and ignores `tokenizer`. Give both to share one configuration. For a prompt with
no text that looks like a special token the two counts agree exactly.

When `summary_max_chars` is omitted and `context_tokens` is known, the effective
limit is `max(12000, context_tokens / 4)`, capped at 400,000 characters. It
counts one character as one token for a conservative budget; the prompt
still asks for a concise summary, so this is an acceptance ceiling, not a target.

Long read-only history searches can optionally suspend the model under macOS
memory pressure:

```json
"pressure_suspend": {
  "min_tool_seconds": 10,
  "estimated_tool_seconds": 10
}
```

This applies only after a complete validated history tool request. Moirai
shuts the model down cleanly, executes the read-only search once, then resumes
the same engine session and sends the result. Restart failure aborts the turn;
the tool is never retried.

A conversation that waits for a client's own tools (see "Client-owned tools in a managed conversation") can be
suspended too, with `client_tool_idle_seconds`, or immediately after every completed client tool-call reply:

```json
"pressure_suspend": {
  "client_tool_idle_seconds": 120,
  "client_tool_stop_on_call": true
}
```

`client_tool_stop_on_call: true` is independent of memory pressure. After the complete call batch has been sent to the
client, the gateway cleanly stops the engine; the next request resumes the same checkpoint and sends the results. A reply
that contains several calls still causes one stop. Shutdown failure is reported as a warning while the canonical
conversation remains usable by replay. When this option is off, the idle policy is unchanged:
when a reply ended with calls for the client's tools and no results have come for that many seconds, **and** macOS
memory is under pressure (the same free-memory check), the engine is shut down cleanly; the conversation stays open and
owned by the gateway. Without pressure nothing is stopped, and the check is made again every `client_tool_idle_seconds`
for as long as the client is silent. The client's next request (or a wake-up) starts the same engine session again. The
shutdown is Moirae's own (`*_shutdown --session-id`: the engine finishes, flushes the session's token history and metadata
and exits), and the restart rebuilds the KV cache and the recurrent state. A Qwen3.5/3.8 engine keeps both on disk (a checkpoint:
moirae/README.md, "Checkpoints of a Qwen3.8 session"), so the restart is a model load and the prefill of what came after the
last checkpoint (a few seconds, whatever the length of the conversation: 2.2 s against 65 s for a 22,000-token
conversation, and 3 to 7 s for the first token after each of 15 suspends of a coding session); an engine without
one (the other models, or Qwen with a picture in the conversation) prefills the whole conversation again. The gateway sends
only the new turn and does not render or tokenize the record again. With other tools, or another model, the record is rendered into a new
session instead. While suspended, `ready` reports `"status": "suspended"` (the proxy's `/ready` is HTTP 503), the
event stream carries a `suspended` event, and the chat client says so. A request that arrives while the engine is being
stopped gets HTTP 429 (the chat client waits and sends it again). Releasing a suspended conversation needs no engine.
Python and C gateways both do this; the setting is not used by other kinds of requests. The ananke dashboard exposes
the immediate policy as **Stop a model upon every tool call**, the idle policy as **Stop an idle model under memory
pressure**, and **Stop a model upon every turn** (`pressure_suspend.client_tool_stop_on_every_turn`: stop after every
completed managed turn, tool calls or not, and resume on the next message); all are off by default. `Z`, `Y` and
`idle-suspend`/`stop-on-tool-call`/`stop-on-every-turn` are the terminal and command-line forms.
It writes the selected settings into the configuration it makes at each start. A gateway
started by hand, without the dashboard, has it only where its configuration says so.

When the rendered active transcript exceeds `context_tokens - reserve_tokens`,
Moirai closes the active engine session, summarizes the older prefix, then starts
a fresh session with that system summary and the recent messages. With
`post_turn_fraction`, a native managed turn can instead finish first and use the
actual `end_offset - start_offset` engine usage for an earlier checkpoint. The
default Qwen discovery configurations and Granite 4.2 30B Extended set this fraction to 0.5.
For an ordinary completed turn, Moirai asks the live session for a summary,
saves it, cleanly shuts the session down and leaves an unseeded replacement.
For a completed client-owned call, the same checkpoint is made in temporary
sessions while the client executes the call; the pending `tool_calls` pair stays
recent, and the next result seeds the replacement. For gateway-owned Qwen or
Granite 4.2 tools, a completed call/result can checkpoint before the next model
continuation, including the token estimate of the result. A stream's
`</think>` marker is not an interruption point: that checkpoint is deferred
until the reply, call or other complete engine boundary. The canonical
conversation and vector history are not rewritten. A compaction warning is
visible to the client.

The summary rolls forward. The gateway remembers what it covers, and later turns send it with
the messages after it, so it is refreshed only when that compacted prompt outgrows the budget
again; the turns in between go to the same session as one new message each. A refresh
summarizes just the messages the summary does not cover yet, after the summary itself (marked
`[earlier summary]` in the request). Messages that do not fit one request of `summary_max_chars`
are summarized in runs, each after the summary of the ones before. So a chat can grow far past
`summary_max_chars`; only a single message longer than that cannot be summarized (HTTP 409), and
the summary itself must stay within it. The summary is kept with the conversation record
(`compaction.json` beside `conversation.json`, private to the user, written atomically), so a restarted
gateway goes on from it, and the C gateway can go on from one the Python gateway saved. It is used only while
the digest of the messages it covers still matches the conversation, so a stale, damaged or foreign file
is ignored and costs one new summary, in runs.

**Progress.** A compaction reports how it goes, in both gateways. Each step is a `compaction_progress` event on
the native `events.subscribe` operation and a streamed native `progress` frame. The OpenAI proxies currently send
`compaction: false`, so an OpenAI-compatible request keeps the existing no-compaction behavior while this
post-turn resume path is being tested. The fields: `phase` (`summarizing`, `starting` the new session, `reading` the
summary and the recent messages
into it, `done` when the replacement is ready to answer or be seeded, or `failed`), `mode` (`session` when the live
session summarizes itself, `runs`
for temporary sessions), `part` and `parts` (the run being summarized, of how many), `tokens` (the pieces of the summary
written so far, in `summarizing`, reported about once a second) and `seconds` since the compaction began. `moirai-chat`
prints a line for each step and the dashboard's terminal view lists the compactions that go on beside the tool calls.
A request that is not streamed has only the events. There is no percentage for writing a summary because its length
is unknown. Reading the replacement prompt reports prefill or replay progress separately. Summary
generation uses reasoning with the conversation's selected effort. That private reasoning is streamed
as bounded `reasoning` events with `purpose: "compaction"`, and the final answer is streamed as
bounded `text` events with the same purpose. `/reasoning show` controls only the reasoning; terminal
clients always display the final summary. The dashboard labels reasoning as compaction reasoning
and ignores the separate summary stream. Only the final answer is persisted as the summary.

After every completed managed turn, both gateways publish `context_usage` with the
active engine's real `used_tokens`, `context_tokens` and `percent`, and the
conversation/model IDs. The dashboard shows this as a persistent meter in
Activity and keeps it separate from the reasoning/tool event rows.

If summarization or replacement fails, Moirai attempts to resume the original
clean engine session and reports the error; it does not silently discard the
pending turn or delete canonical messages. A summary the engine's generation cap cut off (the
reply ends with ETB instead of ETX) is kept up to its last complete sentence, since the cap is
small (512 tokens by default) and the summary prompt asks for at most 250 words; a cut summary
with no complete sentence fails the compaction. Explicit `self`/`<think>`
reasoning is excluded from the summary text but remains live-visible while it
is generated. The error now distinguishes an empty final answer from one that
exceeds the configured character limit.
Compaction currently supports the
catalog's `chatml`, `chatml_no_system` (Zamba2, Kanana), `granite_h`, `devstral`,
`qwen3_5` and `muse` templates.
Fresh and reused summary requests allow thinking. They use the live
conversation's selected effort when one exists, otherwise the model default;
only the final answer is saved.
`reserve_tokens` (2048), `recent_messages` (6) and `summary_max_chars` (12000) are optional
and take the values shown above when left out, except that a known `context_tokens`
raises the omitted summary limit to one quarter of context when that is larger,
up to 400,000 characters. The tokenizer and configured limits are preflighted at startup.

The remaining options suit a model with a long context:

- **`context_tokens` may be left out.** The context is then the limit the installed engine was built with, which it writes
  into every session's metadata (`context.meta`, offset 48), and both gateways read it from the session. An engine
  that does not say its limit, or a limit too small to judge (under `reserve_tokens` + 512), is not compacted. The
  default `reserve_tokens` is 2048, but a model that takes tool results wants more: the dashboard's Qwen configuration
  keeps 6000 tokens for the next reply and the results that follow it.
- **`summary_chunk_chars`** (default `summary_max_chars`) is how much of the conversation one summary request takes. Each
  request costs its own reply (about 20 s of generation on Qwen3.8-27B), so a prefix summarized in twelve requests of
  12,000 characters stalls the chat for minutes where four requests of 36,000 do not. It is capped to what fits the
  engine's context with the summary before it, counting a token for each character, and never below `summary_max_chars`.
  A single message longer than the request is still refused (HTTP 409).
- **`summary_in_session: true`** asks the live session, which already holds the conversation in its KV
  cache, to summarize it, so a compaction costs the summary's reply (a few hundred tokens, about 20 s on Qwen3.8-27B)
  and the small prefill of the new session, where the runs above have to read the whole prefix again. The request is
  one more user turn, with thinking off, that asks for a summary of the whole conversation so far, the earlier summary
  included; it is not written into the conversation record, and the session is replaced afterwards. It applies only
  while the engine session is running and not full; after an idle suspend or a restart, with another template, or when
  the model is at an internal tool continuation, or the reply fails, the older messages are summarized in temporary
  sessions as before. A completed reply that is waiting for client tool results defers its checkpoint when the active
  engine can still fit the result and leaves at least a quarter of the remaining context for a later live summary; the
  incoming result prompt is counted when it arrives. If that check does not leave room for the summary request and its
  bounded output, compaction happens before the result is sent. The summary covers more than the older messages (the
  recent ones too, which are also kept as they were). A reused Muse session may
  choose `assistant to=self` before answering. Its reasoning is allowed at the
  50% checkpoint threshold, but it is excluded from the bounded summary that
  replaces the context. If live summarization fails, the normal low-effort
  temporary-session runs remain the fallback.
- **`managed_only: true`** compacts managed conversations and leaves every other request alone, where compaction is
  otherwise an error for a request that is not a managed conversation.
- **`post_turn_fraction`** is a number greater than zero and at most one. After a
  completed native managed turn or tool call, usage at this fraction of the
  context triggers a checkpoint at the next safe boundary. It reads the actual
  history offsets from `context.meta`, not an estimate of the rendered messages;
  an internal tool continuation also includes the projected result tokens, and a
  client-owned tool continuation is deferred only while its exact incoming result
  leaves enough post-generation room for the live summary. If a
  clean internal-boundary checkpoint cannot be made, Moirai stops before sending
  the continuation. A completed final turn retains its live session when that
  checkpoint fails.
- **`retrieval` with client-owned tools.** A fresh summary-seeded session normally
  uses the model's own `history_semantic_search` tool. A request with client-owned
  tools cannot also offer that gateway tool through the current protocol, so the
  discovered Qwen configuration uses lexical retrieval to put up to two exact
  matching messages beside the summary on resume and before later user prompts.

Discovery (`--discover`, which the dashboard's gateway start uses) gives each installed Qwen3.5/3.8 model this
configuration, with no `context_tokens`, when its `tokenizer.json` and `qwen_vocab_aot.bin` are installed:
`{"reserve_tokens": 6000, "summary_chunk_chars": 36000, "managed_only": true, "summary_in_session": true,
"post_turn_fraction": 0.5, "retrieval": {"mode": "lexical", "limit": 2, "per_turn": true},
"tokenizer": ..., "aot_vocabulary": ...}`.
Both Granite 4.2 30B Extended profiles and both Qwen3.8-27B YaRN 512K profiles use the same settings with
an explicit `context_tokens: 524288` and `reserve_tokens: 262144`.
At 262,144 tokens Moirai requests a summary from the live managed session
at the next safe boundary and persists it for resume. Qwen's hybrid engine
can retain the full 32 GiB 512K FP16 K/V mapping. Its experimental
`qwen3.8-27b-512k-kivi8-g128-q4_k_m` profile keeps the same active limit
with 16.5078125 GiB of K/V, sharing Qwen3.8 weights and multimodal assets
but requiring its own binaries and Metal library. It is discovered after
the ordinary 512K profile; switching cache formats requires replay.
`granite-4.2-30b-512k-q4_k_m`
caps its active FP16 K/V at 278,528 tokens; `granite-4.2-30b-512k-kivi8-g128-q4_k_m`
supports 524,288 active tokens with the same 50% compaction threshold.
The Granite profiles have separate backends and session IDs but share the same 30B weights,
vocabulary, tokenizer and chat format. Granite's opt-in prefill checkpoint
is a standalone backend operation, not a change to gateway idle suspension.

`muse-glimmer-1.5-30b-q4_k` (ordinary FP16 K/V) is discovered before
`muse-glimmer-1.5-30b-kivi8-g128-q4_k` (experimental global KIVI-8) and
`muse-glimmer-1.5-30b-w4a8-q4_k` (INT8 activations on the INT4 weights, as
Meta's engine multiplies them).
All three use the ordinary Muse tokenizer, vocabulary, weights and vision tower,
but each requires its own binaries and Metal library. Their 1M context,
512K managed compaction threshold, client tools and `/fork` behavior match.
Switching profiles cannot reuse another profile's engine checkpoint.
W4A8 takes a prompt about 1.6 times as fast as ordinary Muse and is further
from the reference model: its first choice differs from ordinary Muse's at
about one position in twenty, and a conversation that is replayed (after a
restart without a valid checkpoint, or into a fresh session) can continue
differently at a close call. Moirae's `PERFORMANCE.md` has the measurements.

#### Moving a conversation to another model: `transfer` and `retrieval`

A conversation can be moved to another model (the switch is described under session ownership above).
The target gets the whole conversation when it fits its `compaction` budget, and otherwise the
rolling summary with the messages after it. Two further options matter for that move:

- **`transfer`** takes the same fields as `compaction` and is for the models that keep a fixed-size
  state that already covers their whole history, Mamba-Codestral and RWKV-7. They never compact a
  live session (a summary would only throw their state away), so `compaction` is refused for them;
  `transfer` is used only when a fresh engine session is seeded, after a switch or a restart, and
  never on later turns of a live one. A model has `compaction` or `transfer`, not both. Python
  gateway only: the C gateway has no `transfer`, and switches the model of a managed conversation without the Python
  gateway's replay-style and tool-event checks.
- **`retrieval`**, a field of `compaction` or `transfer`, also gives a session that is seeded from a
  summary the earlier messages that match the question, as they were said, in the same system message:

```json
"retrieval": {
  "model_dir": "~/.moirae/models/all-MiniLM-L6-v2",
  "native_bin": "~/.moirae/bin/minilm/minilm",
  "native_weights": "~/.moirae/weights/all-MiniLM-L6-v2.aot",
  "mode": "hybrid", "limit": 2, "min_score": 0.25
}
```

`mode` is `semantic` (MiniLM over sentence-sized chunks), `lexical` (BM25, which needs no embedder
files) or `hybrid` (both rankings fused; the default). `limit` is how many messages (1-8) and
`min_score` the least cosine similarity that counts as a match, so that a question the conversation never
touched gets nothing. A question longer than 400 characters is cut to that before it is searched. The
embedder starts and stops with each seeding and indexing a conversation takes
seconds (4 s for 62K tokens); a failure costs the excerpts and not the turn, and a model with its own
`history_memory` tool or with `mcp_orchestration` is not given them. The excerpts add up to a few thousand characters beyond the budget
that `reserve_tokens` has to cover. The C gateway does the same in C (`src/retrieval.c`, with the same
MiniLM process as its history search), except for `provider: "python"`, which it refuses at startup;
`tests/e2e_retrieval_parity.py` checks on the real MiniLM that both gateways pick the same excerpts.
Why this exists, and how much it helps, is in `benchmarks/README.md`: a summary kept at most one of
seven planted facts from 10K tokens up, while retrieval found most of them in two seconds.

`"per_turn": true`, also inside `retrieval`, extends this to a session that is already live and holds the
rolling summary: each new message is sent with the earlier messages that match it, ahead of the
question and marked as such. That costs one search per turn (the embedder starts and stops each time),
so it is off by default; it does nothing for a model with tools, memory or orchestration. The
retrieved text is not stored in the conversation.

Conversations on Mamba-Codestral and RWKV-7 can be replayed to and from other models like any other
(`REPLAY_STYLES` in `moirai/chat_templates.py`); RWKV-7's build takes at most 16,384 tokens per prompt, so
a longer conversation needs `transfer`.

## How it works

- One live session at a time (moirae loads one model's weights). The coordinator creates a session, starts its output frontend and backend, and sends each user turn through the input frontend (ACK, NAK retry, CAN error).
- Model IDs are the exact configured IDs returned by native `models` and the proxy's `GET /v1/models`.
  OpenAI requests that omit `model` use the configured default, or the first configured model if no default is set. An unknown
  model is reported by the proxy as HTTP 404 rather than silently selecting another model. Switching models closes the active
  session before starting the selected one.
- A prompt that does not fit the model returns HTTP 400 with `error.code` `context_length_exceeded`, so clients can shorten or compact it instead of retrying; other engine refusals and failures are 502. Configure `compaction` to have the gateway summarize older messages before that happens, including when a reply ended because the engine's context filled (the gateway reads the session's status).
- The proxy accepts `system`, `developer`, `user`, `assistant`, and tool continuation messages, translates them to the
  native shapes, and sends them to either gateway. If a transcript exactly extends the active unmanaged session, the
  gateway sends only the new user turn and reuses the session.
- Model chat layouts are shared through `ananke/chat_templates.json` and `ananke/include/moirae_chat_templates.h`. On a new or rebuilt session the Python gateway renders matching catalog templates and sends them to the frontend in raw mode. ChatML template control tokens are sent as protocol control segments, while message contents remain text. An optional per-model `chat_template` selects a catalog ID independently of the API model ID; invalid explicit IDs fail at startup. See `moirai.qwen.json` for examples.
- Catalog templates follow each model's official chat template, including a leading system message and earlier assistant turns, so a replayed or restarted conversation keeps its system prompt and history for every supported model. `tests/test_chat_template_oracle.py` renders the same conversations through the installed models' Jinja templates and compares. Intentional differences: Qwen's shorter shared default system prompt, and BitNet's explicit BOS token. Mamba-Codestral and Jamba ship no template; Codestral follows the Mistral v3 layout (system text joins the last user turn) and Jamba, a base model, receives only the last user text. The C99 gateway renders the same styles and is compared byte-for-byte with the Python gateway for every catalog template in `tests/test_parity.py`.
- Without a matching catalog template, the Python gateway serializes multi-message history with role labels into user text and the frontend applies its fixed template. This is a compatibility adapter, not native role-aware prompting.
- `<think>` control tokens are passed through as text so UIs can fold reasoning.
- The Python gateway handles SIGINT and SIGTERM, including SIGINT inherited as
  ignored by a detached launcher. It stops accepting connections, waits for an
  active generation, then invokes the configured session shutdown command and
  reaps the backend and output frontend. Shutdown-command failures are logged;
  the command has a 1,210-second limit to allow Qwen's two socket shutdown
  waits. Unresponsive child processes are terminated and then killed if necessary.
- After a gateway restart, ordinary requests create a new engine session and
  clients must send the conversation history again. Explicit managed-session
  requests may instead resume a cleanly stopped session by ID.

## Limits

- Sampling parameters are not supported. Pictures and videos are (Qwen3.8 only, see above). Tool
  messages are accepted only for Granite-H and Qwen client-owned tool continuation; the
  Python gateway rejects unsupported message content instead of silently
  dropping it.
- A reply is as long as the engine lets it be. The native `turn` has no token limit and the proxy does not apply an
  OpenAI request's `max_tokens` or `max_completion_tokens`; the engine's own ceiling (8,192 generated tokens by
  default, reasoning included) ends a reply with `finish: length` (see "A reply that stops in the middle").
- Non-ChatML catalog renderers currently send literal template markers as text, not protocol control tokens; their live compatibility is not established.
- Continue CLI 1.5.47 has completed live, read-only workspace-tool round trips
  with Granite-H and Qwen3.8-27B Q4_K_M; the RWKV-7 FP16 `Read` fixture passed
  6 of 6. The Python adapter also has regression coverage for role
  context, follow-ups, streaming, and larger text prompts, and the C99 gateway answers the
  same fixtures (`tests/test_parity.py`), including client-owned tools.
- A reply cannot be cancelled; if the client disconnects it is drained so the session stays usable.
- Native frames are limited to 32 MiB (room for a few base64 pictures), including conversation, tool schemas, and
  tool-result text; the proxy refuses a larger request body before it forwards it.
- One generation runs at a time. `queue_limit` (default 2) bounds waiting
  requests and `queue_wait` (default 30 seconds) bounds their wait. A full queue
  receives `429`; a timed-out or disconnected queued request receives `503`.
  Through the proxy both responses include `Retry-After: 1`. Requests already generating continue
  to completion if the client disconnects so the model session can be reused.
- Client-owned tool result content is limited to 256 KiB and encoded as text
  data; control-looking content cannot create protocol control segments. The C
  native adapter counts the content bytes. The Python OpenAI adapter counts the
  serialized tool-result wrapper too, so its accepted maximum is slightly below
  256 KiB depending on the tool-call ID.
- The native `metrics` operation exposes aggregate-only admission, first-visible-event,
  generation, engine-start, disconnect-drain, and MCP timing counters. It does
  not include prompts, model output, tool arguments, or tool results.
- Python gateway shutdown waits for active generation and is not an immediate
  cancellation mechanism. A stuck frontend or engine can delay shutdown; forced
  termination of the gateway itself cannot guarantee child cleanup.
- UIs that send side requests (chat titles, tag suggestions) look like new chats and reset the session; disable those features for now.
- Local only: the gateways serve a Unix socket for their own user; the proxy binds to 127.0.0.1 unless it is given a token and origins.

## Aider smoke test

With the gateway and proxy running using `moirai.qwen.json` and Aider installed,
the following connects to the configured Qwen 72B model:

```sh
OPENAI_API_BASE=http://127.0.0.1:8090/v1 OPENAI_API_KEY=unused \
  aider --model openai/qwen2.5-72b-q4 --map-tokens 0 --no-auto-commits \
  --no-show-model-warnings
```

Aider 0.86.2 completed a two-turn edit against a live Qwen 72B model. Moirai
rebuilt the model session between those turns, so exact session reuse with
Aider is not established. Repo mapping was disabled because the local SciPy
binary failed to load; auto-commits were disabled to avoid extra model requests
that can replace the active session. Use the model already loaded to avoid a
model switch.

## Continue CLI tool compatibility

Continue CLI (`cn`) can use a local Moirai OpenAI endpoint without VS Code.
Configure a Granite-H model with the `tool_use` capability:

```yaml
capabilities:
  - tool_use
roles:
  - chat
```

For a read-only validation:

```bash
cn --config ~/.continue/config.yaml --readonly -p \
  "Read README.md and report its first heading. Do not modify files."
```

Moirai returns client-owned calls as OpenAI `tool_calls`; Continue executes the
tool and sends a role `tool` result in the next request. Moirai accepts
OpenAI-style JSON-string or object arguments, validates the requested name, and
never executes the client-owned tool itself. A live Granite-H Q4 round trip
with Continue CLI 1.5.47 successfully read `README.md` and answered
`# myth-of-er`. A 2026-12-04 Qwen3.8 Q4_K_M run through the installed C
gateway and C proxy recovered an exact random file token through `Read`. Its
headless `--format json` response needed Continue's outer wrapper because the
model included prose and a Markdown code fence around the JSON.

## Test

```bash
make test    # Python/C gateway, protocol, proxy, dashboard-client and tool suites
```

The target also runs `tests/check_fixture_leaks.py` at the end. Fake backend and
output roles exit when their gateway or test owner disappears; the final
checker reports any exact `fake_moirae.py backend` or `output` process from this
checkout. It runs only when the target reaches its final step and does not claim
to detect other fixture programs.

`make fuzz` fuzzes the JSON parser, schema validator, MCP client, reflection server and the BPE,
RWKV and WordPiece tokenizers. The tokenizer harnesses need vocabularies: `FUZZ_BPE_VOCAB` and
`FUZZ_WORDPIECE_VOCAB` default to files under `~/.moirae`, `FUZZ_RWKV_TOKENIZER` must be set; each
does nothing without its file. `FUZZ_RUNS`, `FUZZ_SEED` and `FUZZ_ARGS` (for example
`-max_len=16384`) tune a run, and an input that crashes one is saved as `fuzz-crash-<target>.bin`.
With a libFuzzer runtime, `make fuzz FUZZ_LIBFUZZER=1` uses it instead of the built-in mutator.

MCP integration tests are skipped if the optional dependencies are unavailable.
Run them with the MCP environment using
`../.venv/bin/python -m unittest discover -s tests -p test_mcp.py`.

## C99 version

`src/` holds the gateway in C99 with POSIX (posix_spawn, poll, sockets,
file-backed shared mappings) and SQLite for native history. `build/moirai` is a
multicall executable: the public supervisor accepts clients, a state worker owns
the model/conversation state, and `posix_spawn` creates a process per exchange.
The C proxy uses the same supervisor/client-worker shape, with its managed
transcript map in private shared memory. It reads the same config file and serves the common native protocol and
recorded session-reuse surface. Current readiness, `session.current` detail, and
tool-result byte-counting deltas are documented in
[NATIVE_PROTOCOL.md](NATIVE_PROTOCOL.md) and [ROADMAP.md](ROADMAP.md).

```sh
make                      # gateway, MCP servers, C proxy and C chat client; needs ../ananke
build/moirai --config moirai.json [--socket PATH]
make test                 # runs the test suite against the Python and the C gateway
```

On macOS, if the default `cc` cannot find system headers and Xcode's macOS
SDK is available, use `make CC='xcrun --sdk macosx clang'` and pass the same
`CC` setting to `make test`.

`make install` copies the already-built C gateway and MCP servers — `moirai`, `moirai-reflection`, `moirai-timers` and
`moirai-clock` — to `$PREFIX/bin`, and builds and installs the C `moirai-chat` and `moirai-proxy` if needed.
The Python gateway remains in the repository as a reference and test oracle. `PREFIX`
defaults to `$MOIRAI_PATH`, else `$MYTH_OF_ER_HOME/.moirai`, else `~/.moirai`
(`make install PREFIX=/some/dir` overrides that selection). An empty `MOIRAI_PATH` means the default; one that is not
absolute is an error. `make uninstall` removes only those files. Moirae's `make install` does the same for the
engines, under `$MOIRAE_PATH`.

