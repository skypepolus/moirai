/*
 * Test driver that keeps one process alive, as the gateway does.
 * usage: history_session ROOT CONVERSATION_ID CONFIG_JSON
 * stdin: one query per line. For each, prints the result JSON (or "ERROR msg"),
 * then "STATS <bytes hashed so far> <vocabularies loaded so far>".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/history.h"

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    JVal* config = json_parse(argv[3], strlen(argv[3]));
    char* line = NULL;
    size_t capacity = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, stdin)) >= 0) {
        while (length && (line[length - 1] == '\n' || line[length - 1] == '\r')) line[--length] = '\0';
        Buf out = {0};
        char err[512];
        if (history_search(argv[1], argv[2], config, line, &out, err, sizeof err)) printf("ERROR %s\n", err);
        else printf("%s\n", out.p);
        printf("STATS %llu %lu\n", history_hashed_bytes(), history_vocab_loads());
        fflush(stdout);
        buf_free(&out);
    }
    free(line);
    json_free(config);
    return 0;
}
