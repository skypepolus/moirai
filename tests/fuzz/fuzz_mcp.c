/*
 * The MCP client's reading of a server: the initialize reply, paged tool discovery and a tool result,
 * as one stream of lines from a server that says whatever the input says. mcp.c is included so that
 * the harness can reach its static functions without starting a process.
 */
#include "../../src/mcp.c"

#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{}}}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"echo\",\"description\":\"d\","
              "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}}}}],"
              "\"nextCursor\":\"page2\"}}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"tools\":[{\"name\":\"fail\"}]}}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":4,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"hi\"}],"
              "\"structuredContent\":{\"a\":1},\"isError\":false}}\n"),
    FUZZ_SEED("banner line\n"
              "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2024-11-05\"}}\n"
              "{\"jsonrpc\":\"2.0\",\"method\":\"ping\",\"id\":\"s1\"}\n"
              "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/message\"}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":2,\"error\":{\"code\":-32601,\"message\":\"no\"}}\n"),
    FUZZ_SEED("{\"id\":1,\"result\":{}}\n{\"id\":2,\"result\":{\"tools\":[]}}\n"
              "{\"id\":3,\"result\":{\"content\":[1,\"x\",null,{\"type\":\"image\",\"data\":\"\"}],"
              "\"inputRequired\":true}}\n"),
    FUZZ_SEED("\x01{\"protocolVersion\":\"2025-06-18\"}\n"
              "{\"tools\":[{\"name\":\"echo\",\"inputSchema\":{\"type\":\"object\"}},{\"name\":\"b\"}],\"nextCursor\":\"x\"}\n"
              "{\"tools\":[{\"name\":\"c\",\"annotations\":{\"readOnlyHint\":true}}]}\n"
              "{\"content\":[{\"type\":\"text\",\"text\":\"ok\"},{\"text\":\"no type\"}],"
              "\"structuredContent\":{\"n\":[1,2]},\"isError\":true}"),
    FUZZ_SEED_END,
};

/*
 * The same steps as mcp_call_tool, on a stream instead of a process. An input that starts with an odd
 * byte is a list of results, one per line, which the harness answers the requests with in turn; an
 * even first byte is the raw stream a server could write.
 */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    Buf stream_text = {0};
    if (size && (data[0] & 1)) {
        size_t start = 1;
        long id = 0;
        for (size_t index = 1; index <= size; ++index) {
            if (index != size && data[index] != '\n') continue;
            buf_printf(&stream_text, "{\"jsonrpc\":\"2.0\",\"id\":%ld,\"result\":", ++id);
            buf_put(&stream_text, (const char *)data + start, index - start);
            buf_puts(&stream_text, "}\n");
            start = index + 1;
        }
        data = (const uint8_t *)stream_text.p;
        size = stream_text.n;
    }
    int stream[2];
    if (pipe(stream) != 0) {
        buf_free(&stream_text);
        return 0;
    }
    const size_t usable = size < 60000 ? size : 60000; /* what a pipe holds without a reader */
    if (usable && write(stream[1], data, usable) != (ssize_t)usable) abort();
    close(stream[1]);

    char err[256];
    Client client = {0};
    client.in_fd = open("/dev/null", O_WRONLY);
    client.out_fd = stream[0];
    client.deadline = now_seconds() + 5;
    client.err = err;
    client.errlen = sizeof err;

    JVal *initialized = NULL;
    static const char params[] = "{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{}}";
    if (rpc(&client, "initialize", sizeof "initialize" - 1, params, sizeof params - 1, &initialized) == 0) {
        json_free(initialized);
        Discovery discovery = {{0}, 0, {0}, 0};
        if (discover(&client, &discovery) == 0) {
            Buf listing = {0};
            for (size_t index = 0; index < discovery.count; ++index)
                put_tool(&listing, discovery.tools[index], index & 1);
            buf_free(&listing);
        }
        discovery_free(&discovery);
        JVal *result = NULL;
        if (rpc(&client, "tools/call", sizeof "tools/call" - 1, "{}", 2, &result) == 0) {
            Buf formatted = {0};
            (void)format_call_result(result, &formatted, err, sizeof err);
            buf_free(&formatted);
        }
        json_free(result);
    }
    buf_free(&client.rx);
    buf_free(&stream_text);
    close(client.in_fd);
    close(stream[0]);
    return 0;
}
