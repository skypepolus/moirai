#ifndef MOIRAI_PROC_H
#define MOIRAI_PROC_H

#include <sys/types.h>

/*
 * Starting child processes. The gateway is multithreaded, so children are
 * started with posix_spawn rather than fork and exec: fork would run code that
 * is not async-signal-safe in the child and takes locks other threads may hold.
 */

#define PROC_INHERIT (-1)

typedef struct {
    int in_fd, out_fd, err_fd; /* become the child's 0, 1 and 2; PROC_INHERIT keeps the parent's */
    const char* cwd;           /* NULL keeps the parent's */
    char* const* env;          /* NULL: the parent's, without DYLD_INSERT_LIBRARIES and LD_PRELOAD */
    int own_process_group;     /* the child leads a new group, so kill(-pid) reaches its descendants */
} ProcOptions;

/*
 * Starts argv[0], found on the child's PATH like execvp, with argv. Only
 * descriptors 0, 1 and 2 are inherited. Returns 0, or an errno value (the child
 * was not started).
 */
int proc_spawn(char* const argv[], const ProcOptions* options, pid_t* pid);

#endif
