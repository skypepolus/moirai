"""Local test server for the optional MCP client."""
import atexit
import os
import time

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("test-server")
state = os.environ["MCP_TEST_STATE"]
with open(os.path.join(state, "pid"), "w", encoding="utf-8") as output:
    output.write(str(os.getpid()))
atexit.register(lambda: open(os.path.join(state, "stopped"), "w").close())


@server.tool()
def echo(text: str) -> str:
    with open(os.path.join(state, "calls"), "a", encoding="utf-8") as output:
        output.write(text + "\n")
    return "echo: " + text


@server.tool()
def typed(count: int, flag: bool, items: list[str], note: str = "") -> str:
    """Records what it was given, with the types."""
    line = "%s %s %s %s" % (type(count).__name__, flag, items, repr(note))
    with open(os.path.join(state, "calls"), "a", encoding="utf-8") as output:
        output.write(line + "\n")
    return line


@server.tool()
def failure() -> str:
    raise ToolError("intentional failure")


@server.tool()
def slow() -> str:
    open(os.path.join(state, "running"), "w").close()
    time.sleep(10)
    return "late"


@server.tool()
def crash() -> str:
    os._exit(7)


if __name__ == "__main__":
    server.run(transport="stdio")
