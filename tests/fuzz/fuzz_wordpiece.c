/*
 * UTF-8 decoding and the WordPiece tokenizer, with the MiniLM vocabulary: $FUZZ_WORDPIECE_VOCAB, or
 * the one under ~/.moirae when it is installed. Token offsets must lie inside the text and not go
 * backwards; text that decodes must encode back to the same bytes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/buf.h"
#include "../../src/wordpiece.h"
#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("Hello, World! It's 3.14 o'clock."),
    FUZZ_SEED("caf\xc3\xa9 na\xc3\xafve \xe4\xb8\xad\xe6\x96\x87\xe5\xad\x97 \xf0\x9f\x98\x80 \xc3\x9f\xc4\xb0"),
    FUZZ_SEED("unaffable tokenization ##subword [CLS] [SEP] [UNK]"),
    FUZZ_SEED("\x01\x02\t\n\r \xe2\x80\x8b\xef\xbb\xbf zero-width"),
    FUZZ_SEED("\xed\xa0\x80 \xff \xc0\xaf \xf4\x90\x80\x80"),
    FUZZ_SEED_END,
};

static WordPiece *tokenizer;

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    char fallback[1024], err[256];
    const char *path = getenv("FUZZ_WORDPIECE_VOCAB");
    if (!path) {
        snprintf(fallback, sizeof fallback, "%s/.moirae/models/all-MiniLM-L6-v2/vocab.txt",
                 getenv("HOME") ? getenv("HOME") : "");
        path = fallback;
    }
    tokenizer = wordpiece_load(path, err, sizeof err);
    if (!tokenizer) fprintf(stderr, "fuzz_wordpiece: no vocabulary (%s); decoding only\n", err);
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    uint32_t *points = NULL;
    size_t count = 0;
    if (utf8_decode((const char *)data, size, &points, &count) != 0) return 0;
    Buf again = {0};
    utf8_put(&again, points, 0, count);
    if (again.n != size || (size && memcmp(again.p, data, size) != 0)) abort();
    buf_free(&again);
    if (tokenizer) {
        for (int specials = 0; specials < 2; ++specials) {
            WordPieceTokens tokens;
            if (wordpiece_encode(tokenizer, points, count, specials, &tokens) != 0) abort();
            size_t previous_start = 0;
            for (size_t index = 0; index < tokens.count; ++index) {
                if (tokens.ids[index] >= WORDPIECE_VOCAB) abort();
                if (tokens.starts[index] > tokens.ends[index] || tokens.ends[index] > count) abort();
                if (tokens.starts[index] < previous_start && !specials) abort();
                previous_start = tokens.starts[index];
            }
            wordpiece_tokens_free(&tokens);
        }
    }
    free(points);
    return 0;
}
