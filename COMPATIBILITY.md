# Python gateway compatibility matrix

| Client or path | Chat | Streaming | Client-owned tools | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| OpenAI-compatible request shape | Yes | Yes | Yes, Granite-H | `test_gateway.py` | Supported |
| Chatbox/Qwen | Yes | Yes | N/A | Live Qwen 2.5 32B smoke test | Chat only |
| Continue CLI 1.5.47 / Granite-H Q4 | Yes | Yes | Read-only `Read` round trip | Live 2026-11-25 validation plus gateway regression | Supported, read-only |
| Continue write/terminal actions | Not claimed | Not claimed | Not tested | None | Unsupported |
| Cline/Roo | Not claimed | Not claimed | Not tested | None | Unsupported |
| C99 gateway | Basic chat | Basic streaming | No | Existing binary suite | No tool compatibility |

The release gate below covers the repeatable local portions of this matrix.
Live model/client evidence is retained in the roadmap and README; it must be
repeated when the client, model template, or tool protocol changes.
