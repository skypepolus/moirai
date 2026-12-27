/*
 * Test driver for the native MCP client.
 * usage: mcp_tool CONFIG_JSON SERVER                  list the server's tools
 *        mcp_tool CONFIG_JSON SERVER TOOL ARGS_JSON   call one tool
 */
#include <stdio.h>
#include <string.h>

#include "../src/mcp.h"

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) return 2;
    char err[512];
    JVal* config = json_parse(argv[1], strlen(argv[1]));
    McpRegistry registry = {0};
    if (mcp_registry_load(config, &registry, err, sizeof err)) {
        fprintf(stderr, "registry: %s\n", err);
        return 1;
    }
    const McpServer* server = mcp_registry_get(&registry, argv[2]);
    Buf out = {0};
    int rc = argc == 3 ? mcp_list_tools(server, &out, err, sizeof err)
                       : mcp_call_tool(server, argv[3], argv[4], &out, err, sizeof err);
    if (rc) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    puts(out.p);
    return 0;
}
