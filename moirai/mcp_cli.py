"""Discover and explicitly invoke tools on configured local MCP servers."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading

MAX_BYTES = 256 * 1024
MAX_TOOLS = 256
MAX_PAGES = 32
_STDIO_PATCH_LOCK = threading.Lock()


class MCPCommandError(RuntimeError):
    pass


def _object(value, description):
    if not isinstance(value, dict):
        raise MCPCommandError(description + " must be an object")
    return value


def _validate_environment(env, cwd, timeout):
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                            for k, v in env.items()):
        raise MCPCommandError("MCP server env must contain string values")
    if cwd is not None and (not isinstance(cwd, str) or not cwd):
        raise MCPCommandError("MCP server cwd must be a non-empty string")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise MCPCommandError("MCP server timeout must be a positive number")


def _server(config, name):
    servers = _object(config.get("mcp_servers", {}), "mcp_servers")
    if name not in servers:
        raise MCPCommandError("unknown MCP server: " + name)
    server = _object(servers[name], "MCP server")
    if set(server) - {"command", "args", "cwd", "env", "allowed_tools", "timeout"}:
        raise MCPCommandError("unknown MCP server configuration field")
    command = server.get("command")
    args = server.get("args", [])
    env = server.get("env", {})
    cwd = server.get("cwd")
    allowed = server.get("allowed_tools", [])
    timeout = server.get("timeout", 30)
    if not isinstance(command, str) or not command:
        raise MCPCommandError("MCP server command must be a non-empty string")
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise MCPCommandError("MCP server args must be an array of strings")
    _validate_environment(env, cwd, timeout)
    if (not isinstance(allowed, list)
            or not all(isinstance(tool, str) and tool for tool in allowed)
            or len(allowed) != len(set(allowed))):
        raise MCPCommandError("allowed_tools must be an array of distinct tool names")
    return {"command": os.path.expanduser(command), "args": args,
            "cwd": os.path.expanduser(cwd) if cwd else None,
            "env": env, "allowed_tools": allowed, "timeout": timeout}


def _encode(value, description):
    data = json.dumps(value, ensure_ascii=True, allow_nan=False)
    if len(data.encode("utf-8")) > MAX_BYTES:
        raise MCPCommandError(description + " exceeds the size limit")
    return data


def _arguments(text):
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise MCPCommandError("arguments exceed the size limit")
    def reject_constant(value):
        raise MCPCommandError("invalid JSON value: " + value)
    try:
        return _object(json.loads(text, parse_constant=reject_constant), "tool arguments")
    except json.JSONDecodeError as exc:
        raise MCPCommandError("invalid JSON arguments: " + str(exc)) from exc


def _confirm(server, tool, arguments, supplied):
    expected = "CALL " + server + "/" + tool
    print("MCP tool: %s/%s\nArguments: %s" %
          (server, tool, _encode(arguments, "arguments")), file=sys.stderr)
    if supplied is None:
        try:
            print("Type %s to continue: " % expected, end="", file=sys.stderr, flush=True)
            supplied = input()
        except EOFError as exc:
            raise MCPCommandError("confirmation cancelled; no tool call was made") from exc
    if supplied != expected:
        raise MCPCommandError("confirmation did not match; no tool call was made")


async def _discover(client):
    tools = {}
    cursor = None
    seen = set()
    for _ in range(MAX_PAGES):
        page = await client.list_tools(cursor=cursor, cache_mode="bypass")
        for tool in page.tools:
            if tool.name in tools:
                raise MCPCommandError("server returned duplicate tool name: " + tool.name)
            tools[tool.name] = tool
            if len(tools) > MAX_TOOLS:
                raise MCPCommandError("server returned too many tools")
        cursor = page.next_cursor
        if cursor is None:
            _encode([tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                     for tool in tools.values()], "tool listing")
            return tools
        if cursor in seen:
            raise MCPCommandError("server returned a repeated pagination cursor")
        seen.add(cursor)
    raise MCPCommandError("server returned too many tool pages")


def _validate_arguments(tool, arguments):
    from jsonschema import exceptions, validators
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    schema = tool.input_schema
    validator_class = (validators.validator_for(schema, default=None) if "$schema" in schema
                       else validators.Draft202012Validator)
    if validator_class is None:
        raise MCPCommandError("unsupported tool input schema dialect")
    try:
        validator_class.check_schema(schema)
        validator_class(schema, registry=Registry()).validate(arguments)
    except (exceptions.SchemaError, exceptions.ValidationError, Unresolvable) as exc:
        raise MCPCommandError("tool arguments or schema are invalid: " + str(exc)) from exc


async def _run(server, action, tool_name, arguments):
    import anyio
    from mcp import Client, StdioServerParameters
    from mcp.types import CallToolResult
    from mcp.client import stdio
    from .processes import ProcessRegistry

    params = StdioServerParameters(command=server["command"], args=server["args"],
                                   cwd=server["cwd"], env=server["env"])
    registry = ProcessRegistry()
    registry.set_label("mcp:%s" % params.command)
    original_create = stdio._create_platform_compatible_process

    async def register_process(*args, **kwargs):
        return registry.register("mcp_server", await original_create(*args, **kwargs))

    if not _STDIO_PATCH_LOCK.acquire(blocking=False):
        raise MCPCommandError("another MCP server operation is already active")
    stdio._create_platform_compatible_process = register_process
    try:
        return await _run_with_client(params, server, action, tool_name, arguments, registry)
    finally:
        stdio._create_platform_compatible_process = original_create
        _STDIO_PATCH_LOCK.release()


async def _run_with_client(params, server, action, tool_name, arguments, registry):
    import anyio
    from mcp import Client
    from mcp.types import CallToolResult

    with anyio.fail_after(server["timeout"]):
        async with Client(params, read_timeout_seconds=server["timeout"]) as client:
            tools = await _discover(client)
            if action == "list":
                result = {"tools": [
                    dict(tool.model_dump(mode="json", by_alias=True, exclude_none=True),
                         allowed=name in server["allowed_tools"])
                    for name, tool in sorted(tools.items())]}
            else:
                if tool_name not in tools:
                    raise MCPCommandError("configured tool was not advertised by the server")
                _validate_arguments(tools[tool_name], arguments)
                try:
                    call = await client.session.call_tool(
                        tool_name, arguments, read_timeout_seconds=server["timeout"],
                        allow_input_required=True)
                except RuntimeError as exc:
                    raise MCPCommandError("tool result is invalid or unsupported; "
                                          "the call may have executed: " + str(exc)) from exc
                if not isinstance(call, CallToolResult):
                    raise MCPCommandError("tool requested additional input; it was not retried")
                result = {
                    "result": call.model_dump(
                        mode="json", by_alias=True, exclude_none=True),
                }
    result["processes"] = registry.snapshot()
    return result


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def _group_messages(group):
    from builtins import BaseExceptionGroup

    messages = []
    for error in group.exceptions:
        if isinstance(error, BaseExceptionGroup):
            messages.extend(_group_messages(error))
        else:
            messages.append(str(error) or type(error).__name__)
    return messages


def _execute(server, action, tool_name, arguments):
    try:
        from builtins import ExceptionGroup
        import anyio
        import jsonschema
        from mcp.shared.exceptions import MCPError
        from pydantic import ValidationError as MCPValidationError
    except ImportError as exc:
        raise MCPCommandError(
            "MCP requires Python 3.11+ and the optional requirements-mcp.txt dependencies") from exc
    previous_handler = None
    if threading.current_thread() is threading.main_thread():
        previous_handler = signal.signal(signal.SIGTERM, _interrupt)
    try:
        try:
            return anyio.run(_run, server, action, tool_name, arguments)
        except TimeoutError as exc:
            raise MCPCommandError("MCP operation timed out; a tool call may have executed") from exc
        except (MCPError, MCPValidationError, jsonschema.exceptions.ValidationError, OSError) as exc:
            suffix = "; a tool call may have executed" if action == "call" else ""
            raise MCPCommandError("MCP operation failed: " + str(exc) + suffix) from exc
        except ExceptionGroup as exc:
            known, unknown = exc.split((MCPError, MCPCommandError, OSError, TimeoutError,
                                        MCPValidationError))
            if unknown is not None:
                raise
            assert known is not None
            suffix = "; a tool call may have executed" if action == "call" else ""
            raise MCPCommandError("MCP operation failed: " +
                                  "; ".join(_group_messages(known)) + suffix) from exc
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Moirai JSON configuration")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("registry")
    list_parser = commands.add_parser("list")
    list_parser.add_argument("server")
    call_parser = commands.add_parser("call")
    call_parser.add_argument("server")
    call_parser.add_argument("tool")
    call_parser.add_argument("--arguments", required=True, help="JSON object of tool arguments")
    call_parser.add_argument("--confirm", help="exact confirmation for non-interactive use")
    args = parser.parse_args(argv)
    try:
        with open(args.config, encoding="utf-8") as source:
            config = _object(json.load(source), "configuration")
        if args.action == "registry":
            from .mcp_registry import MCPRegistry
            print(_encode({"servers": MCPRegistry(config).list()}, "MCP registry"))
            return 0
        server = _server(config, args.server)
        arguments = None
        tool_name = None
        if args.action == "call":
            tool_name = args.tool
            if tool_name not in server["allowed_tools"]:
                raise MCPCommandError("tool is not in this server's allowed_tools")
            arguments = _arguments(args.arguments)
            _confirm(args.server, tool_name, arguments, args.confirm)
        result = _execute(server, args.action, tool_name, arguments)
        print(_encode(result, "tool result"))
        if args.action == "call" and result["result"].get("isError"):
            print("moirai MCP: tool reported an error", file=sys.stderr)
            return 1
        return 0
    except (MCPCommandError, OSError, ValueError) as exc:
        print("moirai MCP: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("moirai MCP: interrupted; a tool call may have executed", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
