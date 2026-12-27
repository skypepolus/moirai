/* Test driver: reads one hex-encoded UTF-8 text per line and prints "id:start:end" tokens. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/wordpiece.h"

int main(int argc, char** argv) {
    char err[256];
    if (argc != 2) return 2;
    WordPiece* tokenizer = wordpiece_load(argv[1], err, sizeof err);
    if (!tokenizer) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    char* line = NULL;
    size_t capacity = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, stdin)) >= 0) {
        while (length && (line[length - 1] == '\n' || line[length - 1] == '\r')) length--;
        char* bytes = malloc((size_t)length / 2 + 1);
        for (ssize_t i = 0; i + 1 < length; i += 2) {
            char pair[3] = {line[i], line[i + 1], 0};
            bytes[i / 2] = (char)strtol(pair, NULL, 16);
        }
        uint32_t* points;
        size_t count;
        if (utf8_decode(bytes, (size_t)length / 2, &points, &count)) {
            puts("INVALID");
            free(bytes);
            continue;
        }
        WordPieceTokens tokens;
        if (wordpiece_encode(tokenizer, points, count, 0, &tokens)) return 1;
        for (size_t i = 0; i < tokens.count; i++)
            printf("%s%u:%zu:%zu", i ? " " : "", tokens.ids[i], tokens.starts[i], tokens.ends[i]);
        putchar('\n');
        wordpiece_tokens_free(&tokens);
        free(points);
        free(bytes);
    }
    free(line);
    wordpiece_free(tokenizer);
    return 0;
}
