/*
 * The reflection scratchpad server: its state file and its JSON-RPC requests. The input is the
 * contents of the state file, a NUL byte, then request lines (without a NUL byte, only requests).
 * reflection_mcp.c is included so that the harness can reach its static functions; its replies go
 * to standard output, which is sent to /dev/null.
 */
#include <sys/stat.h>

#define main reflection_server_main
#include "../../src/reflection_mcp.c"
#undef main

#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("{\"next_revision\":3,\"candidates\":{\"draft1\":{\"content\":\"Blue is calm.\",\"revision\":1,"
              "\"updated_at\":4102444800},\"b\":{\"content\":\"x\",\"revision\":2,\"updated_at\":1}}}\0"
              "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"reflection_scratchpad\","
              "\"arguments\":{\"action\":\"list\"}}}\n"),
    FUZZ_SEED("\0{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"reflection_scratchpad\","
              "\"arguments\":{\"action\":\"store\",\"candidate_id\":\"d1\",\"text\":\"hello\"}}}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"reflection_scratchpad\","
              "\"arguments\":{\"action\":\"get\",\"candidate_id\":\"d1\"}}}\n"
              "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"reflection_scratchpad\","
              "\"arguments\":{\"action\":\"clear\"}}}\n"),
    FUZZ_SEED("{\"next_revision\":1,\"candidates\":{}}\0"),
    FUZZ_SEED("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n[1]\n\"x\"\n{}\n"),
    FUZZ_SEED_END,
};

static char directory[256];

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    snprintf(directory, sizeof directory, "%s/moirai-fuzz-reflection-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    if (!mkdtemp(directory)) abort();
    config.max_candidates = DEFAULT_CANDIDATES;
    config.max_text_chars = DEFAULT_TEXT_CHARS;
    config.ttl_seconds = DEFAULT_TTL_SECONDS;
    config.directory_n = strlen(directory);
    config.directory = strdup(directory);
    config.name = strdup("state.json");
    config.name_n = strlen(config.name);
    config.path_n = config.directory_n + 1 + config.name_n;
    config.path = malloc(config.path_n + 1);
    snprintf(config.path, config.path_n + 1, "%s/%s", config.directory, config.name);
    config.lock_path = malloc(config.path_n + sizeof ".lock");
    snprintf(config.lock_path, config.path_n + sizeof ".lock", "%s.lock", config.path);
    config.max_state_bytes = config.max_candidates * (config.max_text_chars * 12 + 256) + 4096;
    if (!freopen("/dev/null", "w", stdout)) abort();
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    const uint8_t *separator = memchr(data, 0, size);
    const size_t state_size = separator ? (size_t)(separator - data) : 0;
    const uint8_t *requests = separator ? separator + 1 : data;
    const size_t request_size = size - (size_t)(requests - data);
    unlink(config.path);
    if (state_size) {
        int file = open(config.path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (file < 0 || write(file, data, state_size) != (ssize_t)state_size) {
            perror("fuzz_reflection: writing the state file");
            abort();
        }
        close(file);
    }
    State state;
    char err[256];
    if (load_state(&state, err, sizeof err) == 0) {
        /* What the server wrote itself must load again. */
        if (save_state(&state, err, sizeof err) == 0) {
            State again;
            if (load_state(&again, err, sizeof err) != 0) {
                fprintf(stderr, "fuzz_reflection: its own state does not load: %s\n", err);
                abort();
            }
            state_free(&again);
        }
        state_free(&state);
    }
    size_t start = 0;
    for (size_t index = 0; index <= request_size; ++index) {
        if (index != request_size && requests[index] != '\n') continue;
        if (index > start) handle((const char *)requests + start, index - start);
        start = index + 1;
    }
    fflush(stdout);
    return 0;
}
