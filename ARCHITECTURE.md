# Moirai architecture

This document covers Moirai's implementation. The
[umbrella architecture](https://github.com/skypepolus/myth-of-er/blob/main/ARCHITECTURE.md)
defines the cross-project boundaries.

Moirai is the local coordinator between model clients and Moirae. The two
gateway implementations expose the versioned native protocol over a private
Unix socket. A separate C99 OpenAI proxy is the installed network-facing HTTP
adapter with persisted stateless transcript mapping; the Python proxy remains
the parity reference. Moirae remains the inference engine; conversation adaptation,
process and resource supervision, persistence, and tool policy belong to
Moirai.

## System overview

```mermaid
flowchart LR
    UI["OpenAI-compatible UI<br/>e.g. Chatbox"] -->|HTTP / OpenAI shapes| PROXY["Moirai proxy"]
    PROXY -->|native protocol, Unix socket| NATIVE["Moirai gateway<br/>Python reference or C99 runtime"]
    CHAT["moirai-chat, dashboard"] -->|native protocol, Unix socket| NATIVE
    NATIVE --> COORD["Coordinator<br/>one active conversation/generation"]
    COORD --> CODEC["Wire encoder / reply parser"]
    CODEC -->|stdin / stdout| INPUT["Moirae input frontend"]
    INPUT -->|session protocol| SESSION["Moirae session"]
    SESSION --> OUTPUT["Moirae output frontend"]
    SESSION --> BACKEND["Moirae model backend"]
    OUTPUT -->|wire events| CODEC
    COORD --> MCP["Configured local MCP servers"]
```

The engine-facing shared contract is
[Ananke's wire protocol](https://github.com/skypepolus/ananke/blob/main/docs/PROTOCOL.md).
Moirai does not link against Moirae model internals or invoke model code
directly.

## Implementations and boundary

- **Python reference gateway:** `moirai/server.py` is the entry point.
  `moirai/native.py` serves the native protocol,
  `moirai/coordinator.py` owns conversation and process lifecycle, and
  `moirai/wire.py` handles the Moirae wire events. Baseline operation uses the
  standard library; optional history and MCP features have their own
  dependencies.
- **C99 runtime gateway:** `src/main.c` owns configuration and the shared chat
  state machine, `src/coord.c` owns process/session lifecycle, `src/wire.c`
  handles the engine protocol, and `src/native.c` serves the native protocol.
  `moirai` is a multicall process supervisor: one public-socket process, one
  state worker, and a `posix_spawn` client worker per exchange. Their
  file-backed shared mapping carries queue state, events and approvals; SQLite
  provides native history search.
- **C99 proxy:** `src/proxy.c` is the installed HTTP server. It owns host/port
  binding, explicit managed and persisted stateless managed completion
  requests, the unmanaged fallback, OpenAI message/error shapes, streaming SSE,
  tools, CORS and bearer authentication. It connects to either gateway through
  the native protocol. A supervisor accepts HTTP and spawns a multicall client
  worker for each connection; its transcript mapping is held in file-backed
  shared memory and persisted as before.
- **Python reference proxy:** `moirai/proxy.py` is the parity oracle for
  transcript normalization, mapping state and OpenAI response behavior.

The gateways do not own an HTTP listener, TCP port, `/v1/*`, `/health`,
`/ready`, bearer token, CORS policy, `--host`, or `--port`. The proxy alone owns
those network concerns. The proxy's `host`, `port`, `allowed_origins`, and
`auth_token_env` keys may live in the same JSON file that configures the
gateway; the gateway no longer validates or applies them.

The installed C99 `moirai-chat` is a same-user socket client for streamed
conversation, list/resume/history/title operations, workspace tools and
terminal or gateway approvals. The Python reference client also supports
additional interactive commands and event handling. The dashboard is another
same-user socket client. These clients call native
operations such as `conversation.*`, `events.subscribe`, `approval.*`,
`conversation.suspend`, readiness, and metrics without exposing those
operations through the proxy.

## Request path

1. An OpenAI-compatible client calls the proxy's `GET /v1/models`,
   `GET /health`, `GET /ready`, or `POST /v1/chat/completions`.
2. The proxy translates a model or readiness request to the corresponding
   native operation. For chat, it normalizes the OpenAI transcript, tools, and
   reasoning options into a native `turn`.
3. In default `--stateless managed` mode, the proxy fingerprints completed
   transcript/reply pairs and either continues the matching managed
   conversation, seeds a new one with a compatible history, or falls back to an
   unmanaged native turn. An exact miss may also use a unique, strict suffix of
   the earlier canonical user-message hashes when a client truncated the
   beginning of its transcript. Those bounded hashes are kept in private
   per-conversation sidecar files beside the proxy mapping, not in gateway
   state or in the fixed proxy SHM. `--stateless unmanaged` always uses the
   unmanaged path. The proxy keeps its mapping separately from the gateway.
4. The gateway validates the native frame, acquires bounded generation
   admission and conversation ownership, selects the configured model, and
   finds or creates the matching engine session. A changed model or transcript
   that cannot continue the live session is replayed into a new engine session
   where the model's replay style permits it.
5. The coordinator renders the prompt, starts or resumes the configured Moirae
   processes, and exchanges an input request and reply events with the engine.
   Generation is serialized because one live model session is active at a
   time. Configured MCP calls and history searches remain inside the gateway;
   client-owned tools are returned to the client and are never executed by
   the gateway.
6. The gateway emits typed native events (`started`, `progress`, `warning`,
   `reasoning`, `text`, `tool_call`, `end`, or `error`). The proxy converts them
   back to OpenAI JSON or SSE, including HTTP status and finish reason. Native
   clients consume the same events directly.
7. A clean shutdown releases the active conversation and stops its engine
   children. If a reply client disconnects during generation, the gateway
   drains the reply so the conversation is left in a known state.

Both gateways use the same native exchanges in `tests/native/*.json`. The C
gateway still reuses an OpenAI-shaped internal adapter in `handle_chat`, behind
`src/native.c`; that is an implementation detail, not an HTTP endpoint.

## Configuration and process boundary

Each configured model has commands for `session_create`, `backend`,
`input_frontend`, and `output_frontend`; `shutdown` is optional. The gateway
also reads the default model, model options, conversation/session roots,
timeouts, admission bounds, MCP servers, wake-ups, and the socket setting.
The socket is always served: omit `--socket` to use the configured `socket`
or the default, or pass `--socket PATH` to override it. See
[`moirai.example.json`](./moirai.example.json).

Moirai launches the configured commands as child processes and communicates
over stdin/stdout and the Moirae session protocol. The Unix-socket directory is
private (`0700`), the socket is `0600`, and connections are peer-checked to the
gateway's user. The proxy binds to `127.0.0.1` by default and refuses a
non-loopback bind unless authentication and allowed origins are configured.

## Conversations and ownership

Managed conversations are private canonical records with title, pending state,
completed messages, tool data, and links to model-specific engine sessions.
Python and C use the same conversation and ownership roots and OS locks.
Matching clean links may resume a stopped engine session; otherwise a supported
replay style can seed a new session. Incomplete turns, pending records, and
unclean links are not silently adopted.

The proxy's stateless mapping is not an ownership record. It only tracks
transcript fingerprints and the conversation it last left open, in
`proxy-mapping.json` beside the socket. `moirai-chat` and the dashboard own no
network route into the private conversation/history operations; they use the
socket directly.

## Current limits

- A coordinator has one live model session and serializes generation.
  Different gateway processes can run separate sessions; global model-memory
  limits are not enforced by Moirai.
- The engine protocol has no generation cancellation. A native or proxy client
  may detach, but an active reply is drained.
- Sampling parameters are not supported.
- Client-owned tool execution remains in the client. Configured MCP execution
  remains limited to allowlisted local stdio servers.
- Native frames and proxy bodies are capped at 32 MiB, and client tool results
  at 256 KiB.
- Capability, replay, transfer, evidence-verification, and maintenance
  differences are feature-gated in [COMPATIBILITY.md](COMPATIBILITY.md) and
  Phase 17 of [ROADMAP.md](ROADMAP.md).

## Build and tests

From the moirai repository:

```sh
make          # build the C99 gateway and native C tools; needs ../ananke
make test     # run Python/C gateway, native-protocol, proxy, and tool suites
```

`GatewayFixture` starts a gateway on a private Unix socket and a proxy in front
of it. `fixture.native(...)` exercises native operations; OpenAI-shaped tests
use `fixture.url`. The tests use `tests/fake_moirae.py` as a protocol-compatible
engine stand-in and a fake local MCP server where needed. Backend and output
fixtures exit when the gateway or test owner disappears; `make test` finishes
with an argv-exact leak check for those roles.
