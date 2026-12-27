#ifndef SUITE_PATH_H
#define SUITE_PATH_H

#include <stdlib.h>
#include <string.h>

/* The suite's own home, $MYTH_OF_ER_HOME (the same variable as moirae/include/moirae_paths.h and the dashboard read): an
 * absolute path that stands in for $HOME for the suite's trees ~/.moirae, ~/.moirai and ~/.ananke, so that a whole
 * installation can live in one directory without a second account. Any other `~` is still the real home.
 *
 * suite_home() is the value without trailing slashes, or NULL when it is unset, empty or not absolute;
 * suite_home_invalid() says whether it is set to something that is not absolute (a program refuses to start then: the
 * value is never replaced by the real home). */
static inline const char* suite_home(void) {
    static char home[4096];
    const char* set = getenv("MYTH_OF_ER_HOME");
    size_t n;
    if (!set || set[0] != '/') return NULL;
    n = strlen(set);
    if (n >= sizeof home) return NULL;
    memcpy(home, set, n + 1);
    while (n > 1 && home[n - 1] == '/') home[--n] = '\0';
    return home;
}

static inline int suite_home_invalid(void) {
    const char* set = getenv("MYTH_OF_ER_HOME");
    return set && *set && (set[0] != '/' || strlen(set) >= 4096);
}

/* Whether `rest` (what follows the `~`) names one of the suite's trees: "/.moirae", "/.moirai" or "/.ananke", alone or
 * with a path below it. */
static inline int suite_tree(const char* rest) {
    static const char* const trees[] = {"/.moirae", "/.moirai", "/.ananke"};
    for (size_t i = 0; i < sizeof trees / sizeof *trees; i++) {
        size_t n = strlen(trees[i]);
        if (!strncmp(rest, trees[i], n) && (rest[n] == '/' || rest[n] == '\0')) return 1;
    }
    return 0;
}

/* A malloc'd copy of `path` with a leading `~` (alone or before a `/`) expanded: under $MYTH_OF_ER_HOME for the suite's
 * trees when that is set, else under $HOME. A path that does not start with such a `~`, or a missing HOME, is copied
 * as it is. */
static inline char* suite_expand(const char* path) {
    if (path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char* suite = suite_home();
        const char* base = suite && suite_tree(path + 1) ? suite : getenv("HOME");
        if (base && *base) {
            size_t base_n = strlen(base), rest_n = strlen(path + 1);
            char* result = malloc(base_n + rest_n + 1);
            if (result) {
                memcpy(result, base, base_n);
                memcpy(result + base_n, path + 1, rest_n + 1);
            }
            return result;
        }
    }
    return strdup(path);
}

#endif
