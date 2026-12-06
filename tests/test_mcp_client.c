/*
 * Exercises the native MCP client against tests/fake_mcp.py (a real server
 * built on the MCP SDK). The server is a test fixture; the client under test
 * uses no Python.
 *
 * usage: test_mcp_client PYTHON FAKE_MCP_SCRIPT STATE_DIRECTORY
 */
#include <assert.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../src/mcp.h"
#include "../src/schema.h"

static JVal* parse(const char* text) {
    JVal* value = json_parse(text, strlen(text));
    assert(value);
    return value;
}

static McpRegistry registry_for(const char* python, const char* script, const char* state,
                                const char* timeout) {
    char config[4096];
    snprintf(config, sizeof config,
             "{\"mcp_servers\":{\"local\":{\"command\":\"%s\",\"args\":[\"%s\"],"
             "\"env\":{\"MCP_TEST_STATE\":\"%s\"},"
             "\"allowed_tools\":[\"echo\",\"failure\",\"slow\",\"crash\",\"typed\"],\"timeout\":%s}}}",
             python, script, state, timeout);
    JVal* root = json_parse(config, strlen(config));
    McpRegistry registry;
    char err[256];
    if (mcp_registry_load(root, &registry, err, sizeof err) != 0) {
        fprintf(stderr, "registry: %s\n", err);
        abort();
    }
    json_free(root);
    return registry;
}

static int process_alive(const char* state_path) {
    char path[1024];
    snprintf(path, sizeof path, "%s/pid", state_path);
    FILE* file = fopen(path, "r");
    if (!file) return 0;
    long pid = 0;
    if (fscanf(file, "%ld", &pid) != 1) pid = 0;
    fclose(file);
    return pid > 0 && kill((pid_t)pid, 0) == 0;
}

static int file_has(const char* state_path, const char* name, const char* needle) {
    char path[1024], line[512];
    snprintf(path, sizeof path, "%s/%s", state_path, name);
    FILE* file = fopen(path, "r");
    if (!file) return 0;
    int found = 0;
    while (fgets(line, sizeof line, file)) if (strstr(line, needle)) found = 1;
    fclose(file);
    return found;
}

static void test_schema(void) {
    char err[200];
    const char* text =
        "{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\",\"minLength\":1},"
        "\"n\":{\"type\":\"integer\",\"minimum\":0},\"mode\":{\"enum\":[\"a\",\"b\"]},"
        "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"uniqueItems\":true},"
        "\"either\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}]},"
        "\"nested\":{\"$ref\":\"#/$defs/point\"}},"
        "\"required\":[\"text\"],\"additionalProperties\":false,"
        "\"$defs\":{\"point\":{\"type\":\"object\",\"required\":[\"x\"],"
        "\"properties\":{\"x\":{\"type\":\"number\"}}}}}";
    JVal* schema = json_parse(text, strlen(text));
    assert(schema);
#define VALID(text, expected) do { \
        JVal* instance = json_parse(text, strlen(text)); \
        assert(instance); \
        assert(schema_validate(schema, instance, err, sizeof err) == (expected)); \
        json_free(instance); \
    } while (0)
    VALID("{\"text\":\"hi\"}", 0);
    VALID("{\"text\":\"hi\",\"n\":3,\"mode\":\"a\",\"tags\":[\"x\",\"y\"],\"either\":null,"
          "\"nested\":{\"x\":1.5}}", 0);
    VALID("{}", -1);                                       /* missing required */
    VALID("{\"text\":5}", -1);                             /* wrong type */
    VALID("{\"text\":\"\"}", -1);                          /* minLength */
    VALID("{\"text\":\"a\",\"n\":-1}", -1);                /* minimum */
    VALID("{\"text\":\"a\",\"n\":1.5}", -1);               /* integer */
    VALID("{\"text\":\"a\",\"mode\":\"c\"}", -1);          /* enum */
    VALID("{\"text\":\"a\",\"tags\":[\"x\",\"x\"]}", -1);  /* uniqueItems */
    VALID("{\"text\":\"a\",\"either\":5}", -1);            /* anyOf */
    VALID("{\"text\":\"a\",\"extra\":1}", -1);             /* additionalProperties */
    VALID("{\"text\":\"a\",\"nested\":{}}", -1);           /* $ref + required */
    json_free(schema);

    /* Constraints that are not implemented must reject, never be ignored. */
    JVal* hard = parse("{\"type\":\"object\",\"if\":{\"required\":[\"a\"]}}");
    JVal* any = parse("{}");
    assert(schema_validate(hard, any, err, sizeof err) == -2);
    assert(strstr(err, "if"));
    json_free(hard);
    json_free(any);
    JVal* dialect = parse("{\"$schema\":\"http://json-schema.org/draft-04/schema#\"}");
    any = parse("{}");
    assert(schema_validate(dialect, any, err, sizeof err) == -2);
    json_free(dialect);
    json_free(any);
}

static void test_json_lengths(void) {
    const char text[] = "{\"a\\u0000b\":\"x\\u0000y\"}";
    JVal* value = json_parse(text, sizeof text - 1);
    assert(value && value->type == J_OBJ && value->count == 1);
    assert(value->key_lens[0] == 3);
    assert(value->items[0]->type == J_STR && value->items[0]->len == 3);
    Buf out = {0};
    json_put_value(&out, value);
    assert(out.n == sizeof text - 1 && !memcmp(out.p, text, out.n));
    json_free(value);
    buf_free(&out);
}

int main(int argc, char** argv) {
    assert(argc == 4);
    const char* python = argv[1];
    const char* script = argv[2];
    const char* state = argv[3];
    char err[512];
    Buf out = {0};

    test_schema();
    test_json_lengths();

    McpRegistry registry = registry_for(python, script, state, "20");
    const McpServer* server = mcp_registry_get(&registry, "local");
    assert(server && mcp_tool_allowed(server, "echo") && !mcp_tool_allowed(server, "other"));

    /* Discovery: every tool, sorted by name, with the allowlist applied. */
    assert(mcp_list_tools(server, &out, err, sizeof err) == 0);
    JVal* listing = json_parse(out.p, out.n);
    const JVal* tools = json_get(listing, "tools");
    assert(tools && tools->type == J_ARR && tools->count == 5);
    const char* expected[] = {"crash", "echo", "failure", "slow", "typed"};
    for (size_t i = 0; i < 5; i++) {
        assert(!strcmp(json_str(json_get(tools->items[i], "name")), expected[i]));
        assert(json_get(tools->items[i], "allowed")->boolean == 1);
        assert(json_get(tools->items[i], "inputSchema"));
    }
    json_free(listing);
    buf_free(&out);
    sleep(1);
    assert(!process_alive(state)); /* the server is stopped after listing */

    /* A normal call returns the server's result. */
    assert(mcp_call_tool(server, "echo", "{\"text\":\"hello\"}", &out, err, sizeof err) == 0);
    JVal* call = json_parse(out.p, out.n);
    const JVal* result = json_get(call, "result");
    assert(result && json_get(result, "isError")->boolean == 0);
    assert(strstr(json_get(json_get(result, "content")->items[0], "text")->str, "echo: hello"));
    json_free(call);
    buf_free(&out);
    assert(file_has(state, "calls", "hello"));

    /* Invalid arguments never reach the tool. */
    assert(mcp_call_tool(server, "echo", "{\"text\":5}", &out, err, sizeof err) != 0);
    assert(strstr(err, "tool arguments or schema are invalid"));
    assert(mcp_call_tool(server, "echo", "{}", &out, err, sizeof err) != 0);
    assert(mcp_call_tool(server, "echo", "[1]", &out, err, sizeof err) != 0);
    assert(mcp_call_tool(server, "echo", "not json", &out, err, sizeof err) != 0);
    assert(!file_has(state, "calls", "5"));

    /* Tools outside the allowlist or unknown to the server are refused. */
    assert(mcp_call_tool(server, "missing", "{}", &out, err, sizeof err) != 0);
    McpRegistry narrow;
    {
        char config[2048];
        snprintf(config, sizeof config,
                 "{\"mcp_servers\":{\"local\":{\"command\":\"%s\",\"args\":[\"%s\"],"
                 "\"env\":{\"MCP_TEST_STATE\":\"%s\"},\"allowed_tools\":[\"slow\"]}}}",
                 python, script, state);
        JVal* root = json_parse(config, strlen(config));
        assert(mcp_registry_load(root, &narrow, err, sizeof err) == 0);
        json_free(root);
    }
    assert(mcp_call_tool(mcp_registry_get(&narrow, "local"), "echo", "{\"text\":\"x\"}", &out,
                         err, sizeof err) != 0);
    assert(strstr(err, "allowed_tools"));
    mcp_registry_free(&narrow);

    /* A tool that reports an error is still returned, flagged. */
    buf_free(&out);
    assert(mcp_call_tool(server, "failure", "{}", &out, err, sizeof err) == 0);
    call = json_parse(out.p, out.n);
    assert(json_get(json_get(call, "result"), "isError")->boolean == 1);
    json_free(call);
    buf_free(&out);

    /* A crashing server is reported, not hung on. */
    assert(mcp_call_tool(server, "crash", "{}", &out, err, sizeof err) != 0);
    assert(strstr(err, "may have executed"));
    buf_free(&out);

    /* A slow tool is cut off at the timeout and the server is killed. */
    McpRegistry quick = registry_for(python, script, state, "2");
    time_t start = time(NULL);
    assert(mcp_call_tool(mcp_registry_get(&quick, "local"), "slow", "{}", &out, err,
                         sizeof err) != 0);
    assert(strstr(err, "timed out"));
    assert(time(NULL) - start < 9);
    sleep(1);
    assert(!process_alive(state));
    mcp_registry_free(&quick);
    buf_free(&out);

    /* Configuration problems are caught up front. */
    const char* missing = "{\"mcp_servers\":{\"x\":{\"command\":\"/nonexistent/server\"}}}";
    JVal* bad = json_parse(missing, strlen(missing));
    McpRegistry broken;
    assert(mcp_registry_load(bad, &broken, err, sizeof err) != 0);
    assert(strstr(err, "executable is missing"));
    json_free(bad);
    const char* slash = "{\"mcp_servers\":{\"a/b\":{\"command\":\"/bin/sh\"}}}";
    bad = json_parse(slash, strlen(slash));
    assert(mcp_registry_load(bad, &broken, err, sizeof err) != 0);
    json_free(bad);

    mcp_registry_free(&registry);
    puts("native MCP client checks passed");
    return 0;
}
