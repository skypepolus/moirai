#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ananke_tokenizer.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vocab-aot.bin> < UTF-8 text\n", argv[0]);
        return 2;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror(argv[1]);
        return 1;
    }
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 0) {
        perror(argv[1]);
        close(fd);
        return 1;
    }
    size_t size = (size_t)st.st_size;
    void *mapped = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    size_t capacity = 16384, used = 0;
    char *text = malloc(capacity);
    if (!text) {
        munmap(mapped, size);
        return 1;
    }
    for (;;) {
        if (used == capacity) {
            char *replacement = realloc(text, capacity *= 2);
            if (!replacement) {
                free(text);
                munmap(mapped, size);
                return 1;
            }
            text = replacement;
        }
        ssize_t got = read(STDIN_FILENO, text + used, capacity - used);
        if (got < 0) {
            perror("read");
            free(text);
            munmap(mapped, size);
            return 1;
        }
        if (got == 0) break;
        used += (size_t)got;
    }
    if (used > ANANKE_BPE_MAX_TEXT) {
        fprintf(stderr, "input exceeds tokenizer limit\n");
        free(text);
        munmap(mapped, size);
        return 1;
    }
    static uint32_t tokens[4 * ANANKE_BPE_MAX_TEXT];
    static unsigned char work[ANANKE_BPE_WORK_SIZE(ANANKE_BPE_MAX_TEXT)];
    int count = ananke_bpe_tokenize(
        mapped, size, text, (int)used, tokens,
        sizeof(tokens) / sizeof(tokens[0]), work, sizeof(work));
    free(text);
    munmap(mapped, size);
    if (count < 0) return 1;
    printf("{\"tokens\":%d}\n", count);
    return 0;
}
