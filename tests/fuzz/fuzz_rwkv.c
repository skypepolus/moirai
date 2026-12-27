/*
 * RWKV's trie tokenizer on arbitrary bytes, with the real tokenizer file in $FUZZ_RWKV_TOKENIZER.
 * Without one the harness does nothing. Every token it returns must be a token of the vocabulary and
 * must spell the text it came from.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ananke_rwkv_tokenizer.h>

#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("User: hello\n\nAssistant: <think></think"),
    FUZZ_SEED("\xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x98\x80 caf\xc3\xa9"),
    FUZZ_SEED("<tool_call>{\"name\":\"Read\",\"arguments\":{}}</tool_call>"),
    FUZZ_SEED("\x01\x02\x03 \xff\xfe \xc3 \xf0\x9f"),
    FUZZ_SEED("                                                                "),
    FUZZ_SEED_END,
};

static const void *tokenizer;
static size_t tokenizer_size;
static uint32_t vocabulary;
static uint32_t tokens[65536];

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    const char *path = getenv("FUZZ_RWKV_TOKENIZER");
    int file = path ? open(path, O_RDONLY) : -1;
    struct stat info;
    if (file < 0 || fstat(file, &info) != 0) {
        fprintf(stderr, "fuzz_rwkv: set FUZZ_RWKV_TOKENIZER to an RWKT tokenizer file; running nothing\n");
        return 0;
    }
    tokenizer_size = (size_t)info.st_size;
    void *map = mmap(NULL, tokenizer_size, PROT_READ, MAP_PRIVATE, file, 0);
    close(file);
    tokenizer = map == MAP_FAILED ? NULL : map;
    if (tokenizer) vocabulary = ananke_rwkv_vocab_size(tokenizer, tokenizer_size);
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!tokenizer || !vocabulary || size > ananke_rwkv_max_text()) return 0;
    const int count = ananke_rwkv_tokenize(tokenizer, tokenizer_size, (const char *)data, (int)size, tokens,
                                           sizeof tokens / sizeof tokens[0]);
    if (count < 0) return 0;
    if ((size_t)count > sizeof tokens / sizeof tokens[0]) abort();
    size_t spelled = 0;
    for (int index = 0; index < count; ++index) {
        const uint8_t *bytes;
        size_t length;
        if (tokens[index] >= vocabulary || ananke_rwkv_token_bytes(tokenizer, tokenizer_size, tokens[index], &bytes, &length) != 0)
            abort();
        if (spelled + length > size || memcmp(bytes, data + spelled, length) != 0) abort();
        spelled += length;
    }
    if (spelled != size) abort();
    return 0;
}
