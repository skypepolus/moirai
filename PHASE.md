# Current phase: coding-assistant and MCP foundation

## Status

Moirai currently provides a local OpenAI-compatible chat-completions API with
Python and C99 implementations. Chatbox has been exercised against a real
Qwen2.5-32B Q4_K_M model. Gateway tests use a fake Moirae session. MCP and
coding-agent tool calls are not implemented. The Python gateway supports
catalog-backed chat templates and a role-labeled transcript fallback. Aider
has completed a two-turn live edit smoke test, with a session rebuild between
turns. Live testing with Continue Chat remains pending. The C99 gateway retains
its prior user-text-only behavior.

The next phase is to make moirai a reliable boundary for coding-assistant
clients and a safe orchestrator for tools, without moving agent or MCP logic
into Moirae.

## Architectural boundary

- **Moirai owns:** chat API compatibility, conversation adaptation, MCP
  client connections, tool selection and validation, tool execution, and the
  bounded agent loop.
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

See [ARCHITECTURE.ms](ARCHITECTURE.ms) for the existing request and session
flow.

## MVP scope

1. Establish Continue Chat mode as the first coding-assistant client, using
   the existing OpenAI-compatible endpoint. The Python gateway has a
   text-only role-context adapter; verify actual Continue requests and useful
   code-context behavior before claiming compatibility. Do not claim
   autonomous edit/agent support yet.
2. Add optional, explicitly configured local stdio MCP servers to the Python
   gateway. Discover tools and validate calls against their advertised input
   schemas.
3. Add a bounded moirai-side loop for its configured MCP tools. Because the
   Moirae output protocol is plain text, the MVP may use a strict internal
   tool-request envelope. Buffer a model turn until moirai can distinguish a
   tool request from a final answer.
4. Track client-visible conversation history separately from internal tool
   requests and results, so tool rounds do not invalidate Moirae session
   reuse.
5. Add fake-MCP and fake-model integration tests before exercising a real
   MCP server and model.

## Safety and reliability requirements

- Only configured servers and tools may run. Treat model output and tool
  results as untrusted data.
- Validate tool names, argument schemas, payload sizes, timeouts, and maximum
  tool rounds. Never execute malformed or unknown calls.
- Start with read-only tools. Require explicit user approval before enabling
  side-effecting tools.
- Serialize model generation consistently with the existing one-live-session
  coordinator. Define cancellation and client-disconnect behavior for active
  tool calls.
- Keep streaming correct: do not leak a provisional tool-request envelope as
  assistant text. Initially, streaming may begin only after tool orchestration
  has reached the final answer.

## Completion criteria

- A coding-assistant chat request can include relevant code context and get a
  useful answer through moirai.
- A configured fake MCP tool can be discovered, called, validated, and
  followed by a final model answer.
- Invalid calls, timeouts, tool errors, disconnects, and tool-round limits
  return explicit errors and do not leave a corrupted reusable session.
- The current Chatbox path and existing Python/C gateway tests remain
  functional.
- C99 MCP/tool parity is either implemented in a later phase or clearly
  documented as unsupported; it must not be implied by Python-only support.

## Out of scope for this phase

- Adding MCP or agent orchestration to Moirae.
- Remote MCP transports before local stdio is proven.
- Unrestricted shell, filesystem, network, or other write-capable tools.
- Claiming full Continue/Cline/Roo agent compatibility before tool-call
  request/response behavior is tested with those clients.
