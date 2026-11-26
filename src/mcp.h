#ifndef MOIRAI_MCP_H
#define MOIRAI_MCP_H

#include <stddef.h>

#include "buf.h"
#include "json.h"

/* Limits shared with the Python MCP client. */
#define MCP_MAX_BYTES (256 * 1024)
#define MCP_MAX_TOOLS 256
#define MCP_MAX_PAGES 32

typedef struct {
    char* name;
    char* command;
    char** args;
    size_t nargs;
    char* cwd; /* NULL when unset */
    char** env_keys;
    char** env_values;
    size_t nenv;
    char** allowed;
    size_t nallowed;
    double timeout;
} McpServer;

typedef struct {
    McpServer* servers;
    size_t count;
} McpRegistry;

/*
 * Validates the "mcp_servers" object of a configuration and the servers'
 * executables and working directories. Returns 0, or -1 with *err set.
 */
int mcp_registry_load(const JVal* config, McpRegistry* registry, char* err, size_t errlen);
void mcp_registry_free(McpRegistry* registry);
const McpServer* mcp_registry_get(const McpRegistry* registry, const char* name);

/* 1 when the tool is on the server's allowlist. */
int mcp_tool_allowed(const McpServer* server, const char* tool);

/*
 * Lists a server's tools as {"tools":[{...,"allowed":bool}]} sorted by name.
 * Returns 0, or -1 with *err set.
 */
int mcp_list_tools(const McpServer* server, Buf* out, char* err, size_t errlen);

/*
 * Calls one allowlisted tool after validating the arguments against the
 * tool's advertised input schema. On success *out is {"result":{...}}. A tool
 * that reports isError is still returned; the caller decides how to treat it.
 */
int mcp_call_tool(const McpServer* server, const char* tool, const char* arguments_json,
                  Buf* out, char* err, size_t errlen);

#endif
