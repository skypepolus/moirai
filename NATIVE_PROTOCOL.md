# Moirai native protocol

Status: **version 1. Both gateways serve a common tested core, and it is all they serve** (Python: `moirai/native.py`; C: `src/native.c`).
The gateways have no HTTP endpoints, no TCP port, no bearer token and no CORS: they listen on this socket only
(`--socket PATH`, or the configuration's `socket`; the socket is always on), and the OpenAI-compatible proxy
(`moirai/proxy.py`, `moirai-proxy`) is the one program that listens on the network. One set of recorded exchanges,
`tests/native/*.json`, run by `tests/test_native_recorded.py`, passes against both; `tests/test_native.py` holds the
concurrency cases (busy and detach, events, approvals). The C gateway still builds each `turn` as an OpenAI-shaped request,
runs its chat handler and turns the stream back into frames (it will become a native-shaped core in a later refactor; the
shape is internal now). Where the gateways differ, a *Python today* note says so. It is the outcome of the plan in the root
`TODO.md` ("The OpenAI compatibility layer as a separate proxy"): the gateway keeps one lean protocol of its own, and the proxy
translates to it.

This is not the engine protocol (Moirae's control bytes between a frontend and a backend, in
[Ananke's PROTOCOL.md](../ananke/docs/PROTOCOL.md)). That one stays inside the gateway. This one is what the gateway
offers its clients: the proxy, `moirai-chat`, the ananke dashboard and anything else on the same machine.

Parts marked **new** had no counterpart in the HTTP endpoints the gateways used to have and are new gateway behaviour;
everything else carries over a behaviour that existed (`moirai/server.py`, `moirai/coordinator.py`; `src/main.c`, `src/coord.c`). Section 11 lists the new
parts together.

## 1. Goals and non-goals

Goals:

- Smaller gateways: no HTTP parser, no CORS, no bearer tokens, no OpenAI message, `tool_calls`, finish-reason or error
  shapes, no server-sent events.
- One request, one stream of typed events, so that a proxy, a terminal client and the dashboard read the same thing.
- Nothing that only the OpenAI shape needs. A stateless client's replayed transcript, its `tool_call_id`s, its choice of
  `tool_choice` and its HTTP status codes are the proxy's business.
- Both gateways serve the common recorded operations, so one set of exchanges tests the shared subset (section 12).
  Current implementation deltas are called out in the operation notes and limits.

Non-goals for version 1: sampling parameters (the gateway decodes greedily), cancelling a reply (section 4), token
usage counts (open question, section 13), several requests at once on one connection, any network transport.

## 2. Transport

A stream socket of the `AF_UNIX` family (`SOCK_STREAM`), served by the gateway in place of a TCP port.

- **Path.** `$MOIRAI_PATH/run/moirai.sock` (`MOIRAI_PATH` defaults to `~/.moirai`), or the configuration's `socket` or
  `--socket PATH`. The socket is always served. Omitting `--socket` uses the configuration's `socket` or
  `"default"`; `"socket": "default"` selects the default path. The option itself requires a path.
  The directory is created with mode `0700`, the socket has mode `0600`. A socket path may hold 103 bytes on macOS, so a
  gateway whose path is longer **refuses to start** with a message that says so (the sandbox registry already checks this
  for the engines' sockets: `SOCKET_LIMIT`, `socket_path_too_long`).
- **One gateway per socket.** A gateway takes an exclusive `flock` on `<socket>.lock` first, then removes a stale socket
  file and binds. A held lock means another gateway runs: start-up fails, and the socket is left alone. The file is removed
  at a clean shutdown.
- **Who may connect.** The gateway checks every accepted connection's peer with `getpeereid` (`LOCAL_PEERCRED`) and
  closes one whose effective user is not its own. The modes above are the first line, this is the second; there is no token
  and no origin, because a web page cannot open a Unix socket. Any client that gets in may use every operation, so
  anything that listens on the network (the proxy) decides what it passes on (section 10).
- **Processes.** The installed C99 gateway is a multicall binary. Its public
  supervisor accepts with one process, a state worker owns the canonical
  conversation/model state, and each connection runs as a `posix_spawn` client
  worker. Queue admission, events and approvals are in a private 0600
  file-backed shared mapping. The generation queue (`queue_limit`,
  `queue_wait`) has the same observable behavior.
- **Remote use.** The socket is local. Another machine reaches it through the proxy, or through `ssh -L` forwarding of the
  socket, not directly. Decided: `moirai-chat` is a same-machine client for now. It speaks this protocol over the socket
  and has no network mode (the former `--url`, `--token-env` and use from another machine went with the HTTP endpoints); a
  remote chat client is the proxy's OpenAI endpoint, or later work. `moirai-chat` (`moirai/native_client.py`) and the
  dashboard (terminal, command line and window) use the socket only.

## 3. Frames

Both directions carry **frames**: a 4-byte unsigned length in network byte order (big endian), then that many bytes of
one UTF-8 JSON object. The length is 1 to 33,554,432 (32 MiB, which holds a request with the 16 pictures and videos the
gateway accepts). A frame that is empty, longer, or not a JSON object gets an `invalid_frame` error (if the length was the
fault, before the body is read) and the connection is closed.

A length prefix rather than a line was chosen so that the gateway can refuse an oversized request before it reads or
allocates it, and never scans a 32 MiB base64 picture for a newline. The cost is that `nc` cannot talk to it directly;
clients need to frame their JSON.

Every frame is an object. A reader **ignores keys and event types it does not know**, which is how version 1 can grow
without a version 2.

## 4. Exchanges

A connection carries **one exchange**:

1. The client sends one **request** frame within 10 seconds of connecting (else `timeout` and close).
2. The gateway answers, and closes the connection after its last frame:
   - an operation that answers once is **unary**: one reply frame;
   - a finite operation that answers over time is **streaming**: event frames, then exactly one **terminal** frame;
   - `events.subscribe` is a subscription stream and has no terminal frame until the client disconnects.

A client has no further frames to send. Anything it sends after the request is ignored by a version 1 gateway.

**Closing the connection detaches.** A client that closes (or dies) during a `turn` does not stop the model: the gateway
finishes the reply and records it (`disconnects_drained`), as the old HTTP implementation did, so that the
conversation stays usable; the events are discarded. A new `turn` on that conversation waits behind it in the queue.
`events.subscribe` and `approval.request` end when the client closes (their sections say what that means).

**Cancel.** A reply cannot be stopped today (README, "Limits": the engine has no interrupt). Version 1 therefore has no
cancel, and `hello` says `"cancel": false`. The request `{"v": 1, "op": "cancel"}` is **reserved**: a gateway that cannot do
it answers `unsupported`, and a proxy that sees `cancel: true` in `hello` may send it as a frame on the exchange's own
connection after the request. The proxy maps an OpenAI client that goes away to a detach.

**Request frame.** `{"v": 1, "op": "<name>", ...}`. `v` is the protocol version the client speaks. A gateway that does not
speak it answers `unsupported_version` with `"supported": [1]` (`hello` is how a client learns this first).

**Unary reply.** `{"ok": true, ...}` or `{"ok": false, "error": {...}}`.

**Streaming exchange.** Every frame has `"event": "<type>"`. A failure is **always** an `error` frame, also one before the
first event (an `error` is a terminal frame). That lets a proxy that has not yet written an HTTP status choose one from the
error; after the first event it can only end the stream.

## 5. Errors

`{"event": "error", "error": {...}}` in a stream, `{"ok": false, "error": {...}}` in a unary reply. The object has `code`
(from the table) and `message` (a sentence for a person), and may have more fields.

| `code` | Means | Extra fields | HTTP status (the proxy's, formerly the gateway's) |
| --- | --- | --- | --- |
| `invalid_request` | a field is missing, of the wrong type, out of range, or the combination is refused | `param` | 400 |
| `context_length_exceeded` | the prompt does not fit the model's context (compaction, where configured, did not or could not help) | | 400 with that `code` |
| `invalid_frame` | the frame is empty, too long, or not a JSON object | | (none) |
| `unsupported_version` | the gateway does not speak `v` | `supported` | (none) |
| `unsupported` | an operation or option the gateway does not have (`cancel`, a feature `hello` lacks) | | 404 / 400 |
| `not_found` | an unknown model, approval, or conversation in `conversation.get` | `param` | 404 |
| `conversation_busy` | the conversation is open in another process or gateway (ownership), is not waiting for tool results when `suspend` asks, or otherwise cannot take the request now | | 409 |
| `conflict` | `expect_messages` did not match (section 7.5) | `messages` (what it has) | (none) |
| `queue_full` | the generation queue is full | `retry_after` (seconds) | 429 |
| `busy` | the request waited its `queue_wait` and was not admitted, or the engine cannot be reached now | `retry_after` | 503 |
| `engine_failed` | the engine stopped or failed while generating (`CAN`) or refused for another reason | | 502 |
| `invalid_tool_output` | the model's client-tool request remained invalid after one format-correction attempt; Qwen first rolls back to its pre-prompt checkpoint and otherwise the gateway canonically replays | | 422 |
| `shutting_down` | the gateway is stopping | | 503 |
| `timeout` | the client sent no request in time | | (none) |
| `internal` | anything else | | 500 |

A `message` is for display and may change; a client keys on `code`. Neither a prompt, a reply, a tool argument nor a tool
result appears in an error, as the metrics do not either.

## 6. Identifiers and shared shapes

- **Conversation ID.** 16 hexadecimal digits. The gateway writes them in capitals and accepts either case. The word `new`
  asks for a fresh one.
- **Model ID.** The configured model's ID, as native `models` lists it and the proxy's `GET /v1/models` reports it. `model` may be omitted where a request names a
  new conversation or none: the configured default is used, as now. A conversation's later turns must name its model
  (today's rule for managed requests), because a different one is a switch with replay.
- **Content.** A string, or an array of parts: `{"type": "text", "text": "..."}`,
  `{"type": "image", "url": "data:image/png;base64,..."}` and `{"type": "video", "url": "data:video/mp4;base64,..."}`.
  Pictures and videos are accepted in user messages of a model whose `capabilities.vision` is true, as now (at most 16 of
  them, 2 videos, 16 MiB per picture and 20 MiB per video; data URLs only). The characters a picture marker is made of are removed from text, as
  `images.clean` does today, and no content can make a protocol control segment.
- **Message.** `{"role": "system" | "user" | "assistant" | "tool", "content": Content, ...}`. An assistant message may have
  `tool_calls`: `[{"id": "call_...", "name": "...", "arguments": {...}}]` (`arguments` is an object, not a string of
  JSON). A `tool` message has `call`, the `id` of the call it answers. There is no `developer` role: the proxy sends
  `system`, which is how both gateways treat it today.
- **Tool definition.** `{"name", "description", "parameters"}` (`parameters` is a JSON Schema object). The OpenAI
  `{"type": "function", "function": {...}}` wrapper is the proxy's.
- **Tool results.** Each result's `content` is at most 256 KiB. The C native
  adapter measures those UTF-8 content bytes directly; the Python OpenAI
  adapter measures the serialized tool-call wrapper as well, so boundary-sized
  results can be accepted by one implementation and refused by the other until
  that delta is removed.

## 7. `turn`: one reply

The one streaming operation that runs the model.

### 7.1 Request

```json
{"v": 1, "op": "turn",
 "model": "qwen3.8-27b-q4_k_m",
 "conversation": "new",
 "history": [{"role": "system", "content": "You are terse."}],
 "input": {"role": "user", "content": "Hello"},
 "tools": [{"name": "read_file", "description": "...", "parameters": {"type": "object"}}],
 "thinking": true, "effort": "medium",
 "expect_messages": 12,
 "compaction": true, "stream_tools_text": true}
```

| Field | |
| --- | --- |
| `model` | as in section 6 |
| `conversation` | `"new"`, an ID, or **absent** for an unmanaged turn (7.2) |
| `history` | **new.** Messages that come before `input`: the whole earlier transcript of an unmanaged turn, or the seed of a `new` conversation. Not allowed with an ID |
| `input` | what is new: one `user` message, or, for a conversation whose last reply called client tools, `{"role": "tool_results", "results": [{"call": "call_...", "content": "..."}]}`, **all** of the calls' results and nothing else |
| `tools` | the client's own tools (a model with `capabilities.client_tools`). Empty or absent: none. There is no `tool_choice`: the proxy drops `none` by sending no tools, and the gateway does not force a call |
| `thinking`, `effort` | for a model with `capabilities.reasoning_control`; `effort` is `low`, `medium` or `xhigh`; the others ignore them. As today, a conversation keeps the effort of its first turn |
| `expect_messages` | **new.** With an ID: the turn is refused with `conflict` unless the conversation has exactly this many canonical messages now |
| `compaction` | optional boolean, true by default. `false` bypasses both pre-turn and post-turn compaction for this request |
| `stream_tools_text` | optional boolean, false by default. A terminal client can ask for ordinary model text before a possible tool marker to stream provisionally; tool bodies remain private. `retract` removes a rejected provisional prefix |

### 7.2 Managed and unmanaged

A **managed** turn (`conversation` is `new` or an ID) is what `moirai_session_id` is today: the gateway keeps the
conversation record, and its history search, compaction (unless this turn opts out), MCP orchestration, wake-ups,
replay on another model and checkpointed resume all apply. It takes one `input` and, for `new`, an optional `history`.

An **unmanaged** turn has no `conversation`. It is today's plain request: the gateway keeps no record and applies none of
those (as `compaction` with `managed_only`, history memory and MCP orchestration already refuse or skip a plain
request); it renders `history` plus `input` and reuses the live engine session when that equals what the session already
holds, so a client that replays an extending transcript still gets the cheap path. Every refusal of today's plain path
carries over.

This is what lets the proxy be built in steps: its first version maps **every** OpenAI request to one unmanaged turn
(`messages[:-1]` as `history`, the last as `input`) and changes no behaviour; its second maps a client's stateless
requests onto managed conversations (section 9).

**New for a `new` conversation: `history`.** Today a managed turn takes one user message and no system message (the
default prompt comes from `MOIRAI_DEFAULT_SYSTEM_FILE`), so a proxy cannot start a conversation from a transcript it
chooses to keep. With `history` the gateway records those messages as the conversation's canonical start, **without**
running them, and the engine reads them as part of the first turn's prompt (the replay that a model switch already uses). A
`system` message in `history` replaces the default prompt. `history` needs the model's template to be one the gateway can
render from roles and text alone (`REPLAY_STYLES`); otherwise `unsupported`. It is also `unsupported` for a model that
searches its history or runs MCP tools through a prompt of its own (Granite-H and RWKV-7 with `mcp_orchestration` or
`history_memory`, and no client tools), because that prompt carries only the new message and the seed would never be read;
a Qwen3.5/3.8 model renders the whole record and takes it.

### 7.3 Events

All events come in this order: `started`, then any mix of `progress`, `warning`, `reasoning`, `text` and `tool_call`, then
one terminal frame, `end` or `error`.

| Event | Fields | |
| --- | --- | --- |
| `started` | `conversation`, `model` | first, for a managed turn only (today's `X-Moirai-Session-Id`). The proxy records the ID here |
| `progress` | `kind: "replay"`, `phase: "replaying"`, `current`, `total` | Reading a persisted history or a conversation rendered into a fresh engine |
| `progress` | `kind: "prefill"`, `phase: "prefilling"`, `current`, `total` | Reading only the new prompt, including new input after a checkpoint resume |
| `progress` | `kind: "compaction"`, `phase`, `mode`, `part`, `parts`, `tokens`?, `seconds` | the fields of today's `compaction_progress` (`summarizing`, `starting`, `reading`, `done`, `failed`); today an SSE comment |
| `warning` | `message` | today these are written into the reply text (`[Memory warning: ...]`, "conversation context compacted"); a native client shows them as it likes |
| `reasoning` | `text`, `retry`? | reasoning without its control markers; `retry: true` on the first reasoning piece of a tool-format correction distinguishes it from the previous attempt |
| `retract` | `channel` | erase provisional `text` already shown by a reply that was subsequently rejected before a tool-format retry; clients that buffer provisional text discard it |
| `text` | `text` | the answer |
| `tool_call` | `index`, `id`, `name`, `arguments` (an object) | a call to one of the client's tools, complete, in order; `index` counts from 0 within the reply. Calls the gateway runs itself (MCP, history search) never appear here: they are `gateway` events (8.3) |
| `end` | `finish`, `conversation`?, `messages`? | terminal |
| `error` | `error` | terminal, section 5 |

Clients display `reasoning` and `text` directly. `reasoning_control` describes whether a request can switch
thinking on or off, not which events a model can send. Qwen3.5/3.8 and Granite 4.2 open reasoning in the prompt
unless disabled; DeepSeek R1 always opens it. Muse Glimmer explicitly selects `assistant to=self` in its output
and can answer or call a tool without reasoning. Only the validated call is sent as `tool_call`; the reasoning
of an attempt that needs a correction can already have been streamed.

Prefill and replay report completed work in token-equivalents, including
completed layers within a batch. `total` is the number of tokens still to
process at the start of this engine submission, excluding any restored
prefix. It stays fixed; `0 <= current <= total`. The percentage is
`100 * current / total`. These frames precede the corresponding reply,
never enter its text, and can repeat for another engine call in the same
turn. Only an increasing count or a nonempty reply piece renews the
10-second engine inactivity timer. A zero or repeated count is not a
heartbeat. Time to first token is otherwise unbounded.

`finish` is `stop` (the model ended its reply), `length` (the engine cut it short: at its generation ceiling, 8,192
tokens unless its `MOIRAE_QWEN_MAX_GEN_TOKENS` says otherwise, or at a full context or history; today `ETB`) or
`tool_calls` (the reply ends in the calls above, which the client runs; its next turn is their results). A reply that
ends with the engine's `CAN`
is an `error` with `engine_failed`, not an `end`. For a managed turn `end` also gives `conversation` and `messages`, the
number of canonical messages the conversation holds now, which is what `expect_messages` of the next turn compares with.
(The gateway counts its canonical form, in which an assistant message that called tools is two records; a client cannot
derive the number, and need not.)

Frames are written as the engine produces text, with no buffering beyond what the engine's own output pieces are.

### 7.4 Admission

A turn waits in the queue as a request does today. It is refused before any event with `queue_full` (the queue is full) or
`busy` (it waited `queue_wait` and was not admitted), both with `retry_after`. A managed turn on a conversation another
process has open is `conversation_busy`, and so is one while this gateway has **another** conversation open: a gateway holds
one at a time, so a client releases (`conversation.release`) the open one first, as `moirai-chat` does at `/quit`. A turn on an
ID the gateway has no record of is not `not_found`: as today, it resumes an engine session of that ID if there is one, and
fails if there is none.

### 7.5 What the proxy can rely on

- A conversation grows only at the end, by turns, and a turn's `end` says how long it now is. `expect_messages` makes an
  append conditional on that length, so that a proxy never adds to a conversation someone else (a second proxy, a client
  of the dashboard) changed.
- An interrupted or failed turn leaves the conversation with a pending user turn, which blocks automatic resume and
  switching models, as today (README, "Session ownership and handoff").

## 8. The other operations

All are unary unless said otherwise.

### 8.1 Gateway

- **`hello`** `{"v": 1, "op": "hello"}` ->
  `{"ok": true, "protocol": [1], "gateway": {"implementation": "python" | "c"},
  "features": {"cancel": false, "history_seed": true, "unmanaged_turns": true, "events": true, "approvals": true},
  "limits": {"frame_bytes": 33554432, "tool_result_bytes": 262144}}`. The only operation that works whatever `v` says.
- **`models`** -> `{"ok": true, "default": "...", "models": [{"id": "...", "capabilities": {...}}]}`. `capabilities` is
  `chat_templates.capabilities` as today: `client_tools`, `mcp_orchestration`, `history_memory`, `compaction`,
  `reasoning_control`, `vision` (the C gateway serves the same).
- **`ready`** `{"model"?}` -> readiness: `{"ok": true, "ready": bool, "status": "ready" | "not_loaded" |
  "suspended" | "unhealthy" | "generating" | "busy", "model", "configured"}`. A model that is not ready is not an
  error. Current delta: Python reports `configured` and considers active generation ready; C omits `configured` and
  reports `ready: false, status: "generating"` while a reply is running. Clients should branch on `status`, not only
  `ready`.
- **`metrics`** -> `{"ok": true, "metrics": {...}}`, the aggregate counters, with the same
  rule that they never hold prompts, replies, arguments or results.
- **`session.current`** -> `{"ok": true, "session": {...} | null}`: the open conversation, its model, engine session,
  title, whether it is managed and suspended, the engine's process tree and the machine's memory.

### 8.2 Conversations

- **`conversation.list`** `{"limit"?}` -> `{"ok": true, "conversations": [{"id", "title", "model", "messages", "modified",
  "status", "active"}]}`, newest first, `limit` 1 to 500 (default 50): `conversation_api.listing`.
- **`conversation.get`** `{"id"}` -> `{"ok": true, "id", "title", "model", "status", "active", "modified", "messages":
  [{"role", "content"}]}`. These are the gateway's **canonical records**: its roles include `tool_calls` (the JSON of the
  calls) and the system prompt it added, which is not the `history` form of section 6. Unlike live `turn` events,
  saved assistant `content` retains reasoning markers for replay. Hiding reasoning in a client does not edit it.
- **`conversation.title`** `{"id", "title"}`: sets it (the open conversation only).
- **`conversation.release`** `{"id"}`: closes the open conversation cleanly, so another process may take it.
- **`conversation.fork`** `{"id"}` -> `{"ok": true, "source_id", "conversation_id", "mode": "state" | "replay",
  "engine_id" | null, "state_kind"?, "state_fallback"?, "history_indexes": [string],
  "history_index_fallback"?, "pending_preserved_in_source": false, "message_count"}`.
  The gateway serializes this as a maintenance action, shuts down the open engine cleanly, and publishes an
  independent conversation. `mode: "state"` means a checkpoint-capable Moirae session was copied with
  APFS `clonefile()` and re-keyed; `mode: "replay"` means no durable engine link was attached. A replay fallback is
  valid only for a complete replayable transcript without model-specific controls. The source remains clean and
  resumable; the operation does **not** open the child in the gateway. The next `turn` with `conversation_id` selects it.
  Valid published full-text and vector SQLite indexes are APFS-cloned and their metadata conversation ID is updated
  transactionally. Stale, journaled, incompatible or uncloneable indexes are omitted and reported in
  `history_index_fallback`; this does not change the engine state mode.
- **`conversation.suspend`** `{"id"}`: stops the engine of the open conversation while its client runs the tools of the
  last reply (it must be waiting for their results; else `conversation_busy`). The next `turn` starts it again, from the
  engine's checkpoint where it has one. Suspending a suspended conversation is fine.
- **`conversation.compact`** `{"id"}` -> `{"ok": true, "status": "compacted" | "not_needed"}`. It force-runs the
  model's rolling-summary checkpoint without adding a user or assistant message to the canonical conversation. The
  gateway reports `conversation_busy` or `queue_full` if another request is active, and `engine_failed` if the model
  does not support compaction or the summary cannot be created.

An unknown or invalid ID is `not_found`. `release`, `suspend`, `compact`, `fork` and `title` on a conversation this gateway does
not have open are `conversation_busy`, as today's 409.

### 8.3 `events.subscribe` (streaming)

`{"v": 1, "op": "events.subscribe", "conversation"?: "<ID>"}`. The first frame is `{"event": "subscribed"}` (the
subscription exists from that moment, so a client may act at once and not miss the result). Then one frame per gateway
event until the client closes:

`{"event": "gateway", "sequence": 12, "time": "...", "type": "tool_call", ...}`

The fields besides `event` are today's event objects, unchanged, so the dashboard's code for them carries over. `type` is one
of `wakeup`, `wakeup_failed` (a model woken by a timer or alarm and what it answered), `tool_call`, `tool_result`, `reasoning`, `text`,
`compaction_progress`, `context_usage`, `suspended`, `approval_request` and `approval_decided`.
A compaction model's private reasoning uses the ordinary `reasoning` event
shape with `purpose: "compaction"`; `conversation`, `model` and bounded
`text` stay the same as turn reasoning. The generated final summary uses a
`text` event with the same `purpose`; it is not written into canonical
messages, but subscribers can stream it before the `compaction_progress`
terminal event.
`context_usage` is published after each completed managed turn with `model`, `used_tokens`, `context_tokens` and
`percent` from the active engine session's metadata; a post-turn compaction publishes again for the replacement session.
Server-executed tools publish `tool_call`
followed by `tool_result`; arguments and results are cut at a few KiB, with `truncated`. A validated call the OpenAI
client must execute publishes `tool_call` with `owner: "client"` and no fabricated `tool_result`. `reasoning` carries
`model` and `text`; the gateway publishes the first available chunk at once, then flushes at most 100 ms apart (or at the
2,000-byte bound), so a connected dashboard can follow generation before the reply ends. `conversation` filters. `sequence`
rises by one per event for the gateway as a whole, so a gap shows that a slow reader lost the oldest events (the queue keeps
256); there is no replay in version 1.

### 8.4 Approvals

A client that runs the model's tools on its own machine (`moirai-chat`) asks, before an edit or a command, whether it may
run; the dashboard or another client answers. Today's poll (`wait`, a 60-second abandonment timer) goes away:

- **`approval.request`** (streaming) `{"conversation", "tool", "summary", "detail"?, "can_suspend"?}`. Frames: `{"event":
  "pending", "approval": {"id", "conversation", "tool", "summary", "detail", "can_suspend", "state": "pending"}}`, then
  the terminal `{"event": "decided", "approval": {..., "state": "approved" | "denied" | "suspend" | "withdrawn", "by"}}`.
  **Closing the connection while it is pending withdraws it**, which is what an abandoned client and a client that
  answered at its own terminal ("both") both are. `summary` is cut at 2,000 bytes, `detail` at 8,000, `tool` at 64; at most
  64 are pending (`queue_full` beyond).
- **`approval.list`** -> `{"ok": true, "approvals": [...pending...]}`.
- **`approval.decide`** `{"id", "decision": "approve" | "deny" | "suspend" | "withdraw", "by"?}` -> `{"ok": true,
  "approval": {...}}`. The first decision wins; a second one is `conflict` with the standing `approval`. `suspend`
  approves and has the model stopped while the command runs.

## 9. How the proxy uses it

The installed C proxy (`src/proxy.c`) and Python reference (`moirai/proxy.py`) implement the first two steps of
section 14: every OpenAI request is one unmanaged
turn (`--stateless unmanaged`), or, by default, is mapped onto managed conversations (`--stateless managed`, below).
Content filtering of replayed assistant/tool messages is not built. Prefix truncation of ordinary user turns is handled
by the proxy's user-hash suffix fallback.

The proxy is outside this protocol's scope, and its own document follows its first version. What the protocol must let it
do, and does:

- **OpenAI request to a turn.** `messages[:-1]` to `history`, the last to `input` (or the run of `tool` messages at the end to
  `tool_results`, which an unmanaged turn may continue a transcript with), `tools` unwrapped, `chat_template_kwargs.enable_thinking`
  and `reasoning_effort` to `thinking` and `effort`, `stream: false` by reading to `end`.
- **Reply back.** `text` to `content`, `reasoning` to its own field or the `<think>` text a client expects, `tool_call` to
  `tool_calls` (arguments serialised), `finish` to `finish_reason`, `error` to a status by section 5's last column.
- **Stateless to managed.** The proxy fingerprints the messages it sent to a conversation and the ones it received, and a
  request whose prefix matches continues that conversation with only its new tail; otherwise it starts a `new`
  conversation with `history`, or goes unmanaged. `expect_messages` and `end.messages` keep the mapping honest. The proxy
  releases the conversation it left open before it uses another (a gateway holds one), except one that is answering, and
  reads `conflict`, `conversation_busy`, `not_found`, `unsupported` and `invalid_request` before the first event as "try the
  next way". A `conversation_busy` while another of its requests is with the gateway is a retry (`queue_full`) to its client.
  An exact miss may use a proxy-local, strict suffix match of canonical earlier `user`-message hashes. The stored chain
  must be longer, the match must identify exactly one conversation, and tool-result continuations still require an exact
  match. The sidecars are bounded, hashed and private; this does not change the native operation.
- **Filtering a replayed transcript.** The proxy chooses what goes into `history` and what is left out, by a stable rule
  (once dropped, always dropped, so the text the model sees only grows at its end and the KV cache stays valid). A tool call
  and its result are kept or dropped together. The gateway sees only what it is given and does not know that anything was
  left out.
- **What stays off the network.** See section 10.

## 10. Security

- Reaching the socket needs the gateway's own user (modes, directory, peer check). Within that, every operation is open.
- The proxy is the one place that listens on the network. It exposes
  `/v1/chat/completions`, `/v1/models`, `/v1/moirai/readiness`, `/health`
  and `/ready`, with unversioned `/chat/completions` and `/models`
  compatibility aliases. It does not forward `conversation.*`, `events.subscribe`, `approval.*`, `metrics` or
  `session.current`: those operations reveal history or can approve work on a client's machine, so the dashboard and
  `moirai-chat` use the private socket directly.
- The bearer token, the allowed origins and `Access-Control-*` leave the gateways with HTTP. TLS, if wanted, is the proxy's.
- Prompts, replies and tool data do not appear in errors, logs or metrics, as now.

## 11. What is new

Gateway work that had no former HTTP equivalent, alongside the native replacements for the removed endpoints:

1. The socket, its lock, mode and peer check (section 2), and the 103-byte path check.
2. Frames and exchanges (3, 4), the `error` table (5), `hello` and versions.
3. `turn`: `history` for a `new` conversation (7.2), `expect_messages` and `end.messages`, the typed `reasoning`, `warning`
   and `progress` events, `tool_call` arguments as objects, tools without the OpenAI wrapper.
4. `approval.request` as a stream whose close withdraws it (8.4).
Everything else is a re-serialisation of what the coordinator already yields (`session`, `text`, `control`, `warning`,
`client_tool_call`, `end`; `compaction_progress` and the other bus events), so the coordinators change little: the new code is
the front of each gateway.

## 12. Testing

*Today:* the shared recorded set exists: `tests/native/*.json` (11 exchanges: describes_itself, bad_requests, bad_frames,
unmanaged_turn, managed_conversation, history_seed, client_tools_reasoning, without_thinking, reply_cut_by_the_context,
reply_fails, prompt_too_long), run against both gateways with the fake engine by `tests/test_native_recorded.py`
(`TEST_NATIVE_IMPLEMENTATIONS` defaults to `python,c`). A recording matches objects by subset and lists by exact length,
accepts `~regex` strings, substitutes `${var}`, and merges consecutive text or reasoning frames. `tests/test_native.py`
keeps the concurrency cases, for both gateways.

The 11 recordings run as 22 generated tests, once per gateway. `tests/test_native.py` adds
concurrency, detach, events, approval, socket mode, locking, invalid-path, and default-directory cases. Other native
operations and chat behavior are covered by `tests/test_parity.py`, `test_conversations_api.py`, `test_approvals.py`,
`test_tool_events.py`, and the remaining gateway suites.

## 13. Open questions

1. **Usage counts.** OpenAI clients read `usage` (prompt and completion tokens). The gateway counts neither per reply
   today. A `usage` field in `end` would need the engine's counts; until then the proxy answers without it.
2. **A `status` event** (queued at position N, loading the model, reading the prompt) would let a proxy answer slow
   requests sensibly. The gateway knows these and does not publish them. Not in version 1.
3. **Cancel.** Needs an engine interrupt (Moirae has none); then `hello` says `cancel: true`.
4. **More than one request on a connection** (frames with an `id`). Not needed while a connection is cheap, which on
   `AF_UNIX` it is. The "ignore what you do not know" rule leaves room.
5. **`conversation.get` for a long conversation** returns the whole record. Paging by `after` and `limit` can
   be added without changing the reply for those that fit.
6. **Linux.** `getpeereid` is the BSD and macOS call; Linux has `SO_PEERCRED`. The project targets macOS, and the check
   is one function either way.

## 14. Order of work

Completed: version 1 in both gateways, shared recorded exchanges, both proxy
implementations, the installed C proxy, stateless-to-managed mapping,
socket-only `moirai-chat`, dashboard socket integration, and removal of the
gateways' OpenAI endpoints. Remaining design work is a transcript filter in the
proxy and narrowing the documented Python/C readiness and byte-counting deltas.
