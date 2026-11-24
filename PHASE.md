# Current phase: coding-assistant and MCP foundation

## Status

Moirai currently provides a local OpenAI-compatible chat-completions API with
Python and C99 implementations. Chatbox has been exercised against a real
Qwen2.5-32B Q4_K_M model. Gateway tests use a fake Moirae session. An optional
Python CLI can discover and explicitly call configured local MCP tools; it is
not connected to the model or gateway. Coding-agent tool calls are not
implemented. The Python gateway supports
catalog-backed chat templates and a role-labeled transcript fallback. Aider
has completed a two-turn live edit smoke test, with a session rebuild between
turns. Live testing with Continue Chat remains pending. The C99 gateway retains
its prior user-text-only behavior.

The Python implementation also provides a standalone local terminal chat with
explicit code-file attachments and same-ID Moirae session restart. Its current
coverage includes a live Qwen terminal-to-gateway handoff.
It is a chat interface, not an autonomous coding agent, and does not coordinate
model-resource limits with the HTTP gateway.

The Python gateway and terminal use OS locks and clean-state metadata for
exclusive ownership and incremental handoff. A private canonical JSON
conversation links model-specific engine sessions; eligible ChatML histories
can be replayed to a new model. Incomplete turns and unclean engine sessions
are rejected on normal resume. Python maintenance commands can inspect and
fork completed history after a crash, explicitly stop a linked engine, and
guardedly collect unreferenced engine directories. These commands require
operator checks for non-cooperating users and have isolated fake-engine tests,
not live crash tests. A live Qwen 32B/72B/32B replay was exercised. The C99
gateway does not participate.

The next phase is to make moirai a reliable boundary for coding-assistant
clients and a safe orchestrator for tools, without moving agent or MCP logic
into Moirae. Implement the planned features in Python first; defer
high-performance C versions until the Python feature set is complete.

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

## MVP scope

1. Establish Continue Chat mode as the first coding-assistant client, using
   the existing OpenAI-compatible endpoint. The Python gateway has a
   text-only role-context adapter; verify actual Continue requests and useful
   code-context behavior before claiming compatibility. Do not claim
   autonomous edit/agent support yet.
   The standalone terminal UI is an additional local chat path and does not
   replace this compatibility target.
2. Extend the optional, explicitly configured local stdio MCP client beyond its
   current standalone CLI once gateway policy and lifecycle are designed.
   The CLI discovers tools and validates explicitly confirmed calls.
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
- Hold the per-session ownership lock through engine shutdown and history
  updates; reject simultaneous ownership. On crash, verify child processes and
  reconcile incomplete history before allowing a handoff. Resource limits for
  different sessions remain a separate decision.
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
- C99 MCP/tool parity is deferred until the planned Python features are
  complete; it must not be implied by Python-only support.

## Out of scope for this phase

- Adding MCP or agent orchestration to Moirae.
- Remote MCP transports before local stdio is proven.
- Unrestricted shell, filesystem, network, or other write-capable tools.
- Claiming full Continue/Cline/Roo agent compatibility before tool-call
  request/response behavior is tested with those clients.
