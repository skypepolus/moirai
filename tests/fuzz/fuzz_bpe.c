/*
 * The BPE tokenizer on arbitrary bytes, with a real vocabulary: $FUZZ_BPE_VOCAB, or the Granite one
 * under ~/.moirae when it is installed. Without a vocabulary the harness does nothing.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ananke_tokenizer.h>

#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("Hello, world! The quick brown fox jumps over the lazy dog."),
    FUZZ_SEED("\xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x98\x80 caf\xc3\xa9 na\xc3\xafve"),
    FUZZ_SEED("def f(x):\n    return x * 2  # comment\n\n\t\t  \r\n"),
    FUZZ_SEED("<|im_start|>system\nYou are helpful.<|im_end|>"),
    FUZZ_SEED("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    FUZZ_SEED("\xff\xfe\xed\xa0\x80\xc0\xaf bad utf-8 \xf8\x88\x80\x80\x80"),
    FUZZ_SEED_END,
};

static const void *vocabulary;
static size_t vocabulary_size;
static uint32_t tokens[ANANKE_BPE_MAX_TEXT];
static unsigned char work[ANANKE_BPE_WORK_SIZE(ANANKE_BPE_MAX_TEXT)] __attribute__((aligned(16)));

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    char fallback[1024];
    const char *path = getenv("FUZZ_BPE_VOCAB");
    if (!path) {
        snprintf(fallback, sizeof fallback, "%s/.moirae/bin/granite-4.0-h-small/qwen_vocab_aot.bin",
                 getenv("HOME") ? getenv("HOME") : "");
        path = fallback;
    }
    int file = open(path, O_RDONLY);
    struct stat info;
    if (file < 0 || fstat(file, &info) != 0) {
        fprintf(stderr, "fuzz_bpe: no vocabulary at %s (set FUZZ_BPE_VOCAB); running nothing\n", path);
        return 0;
    }
    vocabulary_size = (size_t)info.st_size;
    void *map = mmap(NULL, vocabulary_size, PROT_READ, MAP_PRIVATE, file, 0);
    close(file);
    vocabulary = map == MAP_FAILED ? NULL : map;
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!vocabulary || size > ANANKE_BPE_MAX_TEXT) return 0;
    const int count = ananke_bpe_tokenize(vocabulary, vocabulary_size, (const char *)data, (int)size, tokens,
                                          ANANKE_BPE_MAX_TEXT, work, sizeof work);
    if (count < -1 || count > ANANKE_BPE_MAX_TEXT) abort();
    return 0;
}
