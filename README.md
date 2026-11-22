# moirai

Coordinator, interface and UI.

The first milestone is an OpenAI-compatible gateway on localhost, so an open source chat UI (Open WebUI, LibreChat, Chatbox, ...) can talk to a [moirae](https://github.com/skypepolus/moirae) engine. It uses only the Python 3.9+ standard library and drives moirae solely through the wire protocol ([ananke/docs/PROTOCOL.md](https://github.com/skypepolus/ananke)).

See [ARCHITECTURE.ms](ARCHITECTURE.ms) for the request flow and session lifecycle, [PHASE.md](PHASE.md) for the current coding-assistant/MCP phase, and [ROADMAP.md](ROADMAP.md) for planned milestones.

## Run

```bash
cp moirai.example.json moirai.json     # point it at your built moirae binaries
python3 -m moirai --config moirai.json # http://127.0.0.1:8080/v1
```

In the chat UI add an OpenAI-compatible connection with base URL `http://127.0.0.1:8080/v1` and any API key.

Endpoints: `GET /v1/models`, `POST /v1/chat/completions` (streaming and not), `GET /health`.

## How it works

- One live session at a time (moirae loads one model's weights). The coordinator creates a session, starts its output frontend and backend, and sends each user turn through the input frontend (ACK, NAK retry, CAN error).
- Model IDs are the exact configured IDs returned by `GET /v1/models`. Requests that omit `model` use the configured default, or the first configured model if no default is set. An unknown model returns HTTP 404 rather than silently selecting another model. Switching models closes the active session before starting the selected one.
- The Python gateway accepts `system`, `developer`, `user`, and `assistant` text messages, including text parts in content arrays. If a request exactly extends the active transcript, it sends only the new user message and reuses the session.
- Model chat layouts are shared through `ananke/chat_templates.json` and `ananke/include/moirae_chat_templates.h`. On a new or rebuilt session the Python gateway renders matching catalog templates and sends them to the frontend in raw mode. ChatML template control tokens are sent as protocol control segments, while message contents remain text. An optional per-model `chat_template` selects a catalog ID independently of the API model ID; invalid explicit IDs fail at startup. See `moirai.qwen.json` for examples.
- Without a matching catalog template, the Python gateway serializes multi-message history with role labels into user text and the frontend applies its fixed template. This is a compatibility adapter, not native role-aware prompting. Some catalog templates do not preserve all roles; verify their behavior before using them with coding assistants. The C99 gateway ignores `chat_template` and retains its user-text-only behavior.
- `<think>` control tokens are passed through as text so UIs can fold reasoning.

## Limits

- Tool messages, image/multimodal content, and sampling parameters are not supported. The Python gateway rejects unsupported message roles and non-text content instead of silently dropping them.
- Non-ChatML catalog renderers currently send literal template markers as text, not protocol control tokens; their live compatibility is not established.
- Continue Chat compatibility has not yet been smoke-tested against the live client. The Python adapter has regression coverage for role context, follow-ups, streaming, and larger text prompts; the C99 gateway does not yet preserve role context.
- A reply cannot be cancelled; if the client disconnects it is drained so the session stays usable.
- UIs that send side requests (chat titles, tag suggestions) look like new chats and reset the session; disable those features for now.
- Local only: it binds to 127.0.0.1 and has no authentication.

## Aider smoke test

With the Python gateway running using `moirai.qwen.json` and Aider installed,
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

## Test

```bash
make test    # wire codec and gateway against a fake moirae session
```

## C99 version

`src/` holds the same gateway in C99 with POSIX (fork/exec, poll, pthreads, sockets) and no
third-party dependencies. It reads the same config file and offers the same endpoints, session
reuse rules and limits.

```sh
make                      # builds build/moirai; needs ../ananke (include/moirae_wire.h)
build/moirai --config moirai.json [--host 127.0.0.1] [--port 8080]
make test                 # runs the test suite against the Python and the C gateway
```

Chunked request bodies are refused with HTTP 411; send a `Content-Length`.
