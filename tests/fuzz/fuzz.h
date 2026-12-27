#ifndef MOIRAI_FUZZ_H
#define MOIRAI_FUZZ_H

#include <stddef.h>
#include <stdint.h>

/* A seed input of a harness; the list ends with FUZZ_SEED_END. */
typedef struct {
    const char *data;
    size_t size;
} FuzzSeed;

/* A string literal, which may hold NUL bytes: its size is the whole literal. */
#define FUZZ_SEED(text) {text, sizeof(text) - 1}
#define FUZZ_SEED_END {NULL, 0}

extern const FuzzSeed FUZZ_SEEDS[];

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
/* Optional: a harness that needs set-up defines it, and the driver calls it. */
int LLVMFuzzerInitialize(int *argc, char ***argv);

#endif
