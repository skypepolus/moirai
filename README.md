# moirai

Coordinator, interface and UI.

The first milestone is an OpenAI-compatible gateway on localhost, so an open source chat UI (Open WebUI, LibreChat, Chatbox, ...) can talk to a [moirae](https://github.com/skypepolus/moirae) engine. It uses only the Python 3.9+ standard library and drives moirae solely through the wire protocol ([ananke/docs/PROTOCOL.md](https://github.com/skypepolus/ananke)).

## Run

```bash
cp moirai.example.json moirai.json     # point it at your built moirae binaries
python3 -m moirai --config moirai.json # http://127.0.0.1:8080/v1
```

In the chat UI add an OpenAI-compatible connection with base URL `http://127.0.0.1:8080/v1` and any API key.

Endpoints: `GET /v1/models`, `POST /v1/chat/completions` (streaming and not), `GET /health`.

## How it works

- One live session at a time (moirae loads one model's weights). The coordinator creates a session, starts its output frontend and backend, and sends each user turn through the input frontend (ACK, NAK retry, CAN error).
- Engines keep the history. A request whose earlier user turns match the live session sends only its last user message; anything else (new chat, edited history, another model) closes the session and starts a new one, which reloads the model.
- `<think>` control tokens are passed through as text so UIs can fold reasoning.

## Limits

- System prompts, earlier assistant turns and sampling parameters in the request are ignored: the protocol has no way to supply them yet.
- A reply cannot be cancelled; if the client disconnects it is drained so the session stays usable.
- UIs that send side requests (chat titles, tag suggestions) look like new chats and reset the session; disable those features for now.
- Local only: it binds to 127.0.0.1 and has no authentication.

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
