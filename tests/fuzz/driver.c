/*
 * Fuzz driver. Every harness in this directory defines LLVMFuzzerTestOneInput, so it runs under
 * libFuzzer where the toolchain has it (make fuzz FUZZ_LIBFUZZER=1). Apple's clang does not ship the
 * libFuzzer runtime, so this driver supplies a main that mutates the harness's seed inputs with a
 * fixed-seed generator and feeds each result to it, under AddressSanitizer and UBSan. It is not
 * coverage guided: it finds shallow bugs reproducibly, and a run is cheap enough for every change.
 *
 *   fuzz_<target> [-runs=N] [-seed=S] [-max_len=L] [file or directory ...]
 *
 * Files and directories add inputs to the harness's own seeds. An input that makes a run die is
 * written to fuzz-crash-<target>.bin in $FUZZ_CRASH_DIR (default: the current directory); running the
 * binary with that file as its only argument and -runs=0 replays it.
 */
#include <dirent.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fuzz.h"

#define MAX_INPUTS 4096

/* The default for a harness that needs no set-up; a harness's own definition replaces it. */
__attribute__((weak)) int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    return 0;
}

static unsigned char *inputs[MAX_INPUTS];
static size_t input_sizes[MAX_INPUTS];
static size_t input_count;
static unsigned char *current;
static size_t current_size;
static const char *target = "target";
static uint64_t state = 0x9e3779b97f4a7c15ull;

static uint64_t next_random(void) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545f4914f6cdd1dull;
}

static size_t below(size_t limit) { return limit ? (size_t)(next_random() % limit) : 0; }

static void dump_current(void) {
    const char *directory = getenv("FUZZ_CRASH_DIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/fuzz-crash-%s.bin", directory ? directory : ".", target);
    FILE *file = fopen(path, "wb");
    if (!file) return;
    if (current) fwrite(current, 1, current_size, file);
    fclose(file);
    fprintf(stderr, "fuzz: the input is saved in %s\n", path);
}

static void on_signal(int signal_number) {
    dump_current();
    signal(signal_number, SIG_DFL);
    raise(signal_number);
}

void __sanitizer_set_death_callback(void (*callback)(void)) __attribute__((weak));

static void add_input(const unsigned char *data, size_t size) {
    if (input_count == MAX_INPUTS) return;
    inputs[input_count] = malloc(size ? size : 1);
    if (!inputs[input_count]) return;
    memcpy(inputs[input_count], data, size);
    input_sizes[input_count++] = size;
}

static void add_path(const char *path) {
    struct stat info;
    if (stat(path, &info) != 0) {
        fprintf(stderr, "fuzz: cannot read %s\n", path);
        exit(2);
    }
    if (S_ISDIR(info.st_mode)) {
        DIR *directory = opendir(path);
        struct dirent *entry;
        while (directory && (entry = readdir(directory))) {
            char child[1024];
            if (entry->d_name[0] == '.') continue;
            snprintf(child, sizeof child, "%s/%s", path, entry->d_name);
            add_path(child);
        }
        if (directory) closedir(directory);
        return;
    }
    FILE *file = fopen(path, "rb");
    if (!file) return;
    unsigned char *data = malloc((size_t)info.st_size + 1);
    size_t size = data ? fread(data, 1, (size_t)info.st_size, file) : 0;
    fclose(file);
    if (data) add_input(data, size);
    free(data);
}

static const char *const WORDS[] = {
    "{", "}", "[", "]", "\"", ",", ":", "\\", "\\u", "\\ud800", "\\udc00", "\\u0000", "null", "true", "false",
    "-0", "1e999", "-1e999", "1.5e-320", "0.1", "9007199254740993", "\n", "\r\n", "\t", "\xc3", "\xff", "\xed\xa0\x80",
    "\xf4\x90\x80\x80", "{\"", "\":", "[[", "]]", "{}", "[]", "\"\"", "$ref", "type", "properties", "required",
    "enum", "pattern", "items", "minimum", "additionalProperties", "\"jsonrpc\":\"2.0\"", "\"id\":1", "\"result\"",
    "\"tools\"", "\"name\"", "\"content\"", "\"nextCursor\"", "\"isError\"", "\"inputSchema\"",
};

static size_t mutate(unsigned char *data, size_t size, size_t capacity) {
    const size_t rounds = 1 + below(4);
    for (size_t round = 0; round < rounds; ++round) {
        switch (below(9)) {
        case 0:
            if (size) data[below(size)] ^= (unsigned char)(1u << below(8));
            break;
        case 1:
            if (size) data[below(size)] = (unsigned char)next_random();
            break;
        case 2:
            if (size < capacity) {
                const size_t at = below(size + 1);
                memmove(data + at + 1, data + at, size - at);
                data[at] = (unsigned char)next_random();
                ++size;
            }
            break;
        case 3:
            if (size) {
                const size_t at = below(size);
                memmove(data + at, data + at + 1, size - at - 1);
                --size;
            }
            break;
        case 4:
            if (size) {
                const size_t at = below(size), length = 1 + below(16 < size - at ? 16 : size - at);
                memmove(data + at, data + at + length, size - at - length);
                size -= length;
            }
            break;
        case 5:
            if (size) {
                const size_t at = below(size), length = 1 + below(32 < size - at ? 32 : size - at);
                if (size + length <= capacity) {
                    unsigned char copy[32];
                    memcpy(copy, data + at, length);
                    memmove(data + at + length, data + at, size - at);
                    memcpy(data + at, copy, length);
                    size += length;
                }
            }
            break;
        case 6:
        case 7: {
            const char *word = WORDS[below(sizeof WORDS / sizeof WORDS[0])];
            const size_t length = strlen(word), at = below(size + 1);
            if (size + length <= capacity) {
                memmove(data + at + length, data + at, size - at);
                memcpy(data + at, word, length);
                size += length;
            }
            break;
        }
        default:
            if (input_count) {
                const size_t other = below(input_count);
                const size_t length = input_sizes[other] ? 1 + below(input_sizes[other]) : 0;
                const size_t from = input_sizes[other] ? below(input_sizes[other] - length + 1) : 0;
                const size_t at = below(size + 1);
                if (length && size + length <= capacity) {
                    memmove(data + at + length, data + at, size - at);
                    memcpy(data + at, inputs[other] + from, length);
                    size += length;
                }
            }
            break;
        }
    }
    return size;
}

int main(int argc, char **argv) {
    long runs = 10000;
    size_t max_len = 4096;
    const char *slash = strrchr(argv[0], '/');
    target = slash ? slash + 1 : argv[0];
    for (const FuzzSeed *seed = FUZZ_SEEDS; seed->data; ++seed) add_input((const unsigned char *)seed->data, seed->size);
    for (int index = 1; index < argc; ++index) {
        if (!strncmp(argv[index], "-runs=", 6)) runs = atol(argv[index] + 6);
        else if (!strncmp(argv[index], "-seed=", 6)) state ^= (uint64_t)atoll(argv[index] + 6) * 0x9e3779b97f4a7c15ull;
        else if (!strncmp(argv[index], "-max_len=", 9)) max_len = (size_t)atol(argv[index] + 9);
        else add_path(argv[index]);
    }
    if (max_len < 16) max_len = 16;
    LLVMFuzzerInitialize(&argc, &argv);
    current = malloc(max_len + 64);
    if (!current) return 2;
    signal(SIGSEGV, on_signal);
    signal(SIGBUS, on_signal);
    signal(SIGABRT, on_signal);
    signal(SIGILL, on_signal);
    signal(SIGFPE, on_signal);
    if (__sanitizer_set_death_callback) __sanitizer_set_death_callback(dump_current);

    /* Every input once, as it is. */
    for (size_t index = 0; index < input_count; ++index) {
        current_size = input_sizes[index] < max_len ? input_sizes[index] : max_len;
        memcpy(current, inputs[index], current_size);
        LLVMFuzzerTestOneInput(current, current_size);
    }
    for (long run = 0; run < runs && input_count; ++run) {
        const size_t source = below(input_count);
        current_size = input_sizes[source] < max_len ? input_sizes[source] : max_len;
        memcpy(current, inputs[source], current_size);
        current_size = mutate(current, current_size, max_len);
        LLVMFuzzerTestOneInput(current, current_size);
    }
    fprintf(stderr, "%s: %zu inputs, %ld mutated runs, no crash\n", target, input_count, runs);
    return 0;
}
