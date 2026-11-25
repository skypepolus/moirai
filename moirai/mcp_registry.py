"""Validated, namespaced registry for configured local MCP servers."""
from __future__ import annotations

from .mcp_cli import MCPCommandError, _object, _server


class MCPRegistry:
    def __init__(self, config):
        self.config = _object(config, "configuration")
        self.servers = self._servers()

    def _servers(self):
        configured = _object(self.config.get("mcp_servers", {}), "mcp_servers")
        result = {}
        for name in configured:
            if not isinstance(name, str) or not name or "/" in name:
                raise MCPCommandError("MCP server names must be non-empty and cannot contain '/'")
            result[name] = _server(self.config, name)
        return result

    def list(self):
        return {
            name: {
                "cwd": bool(server["cwd"]),
                "environment_keys": sorted(server["env"]),
                "allowed_tools": list(server["allowed_tools"]),
                "timeout": server["timeout"],
            }
            for name, server in self.servers.items()
        }

    def get(self, name):
        if name not in self.servers:
            raise MCPCommandError("unknown MCP server: " + name)
        return self.servers[name]

    def validate_namespaced_tool(self, qualified):
        if not isinstance(qualified, str) or qualified.count("/") != 1:
            raise MCPCommandError("namespaced tool must be server/tool")
        server, tool = qualified.split("/", 1)
        config = self.get(server)
        if tool not in config["allowed_tools"]:
            raise MCPCommandError("tool is not in this server's allowed_tools")
        return server, tool
