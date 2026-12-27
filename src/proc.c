#include "proc.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern char** environ;

/* The value of NAME in a NULL-terminated environment, or NULL. */
static const char* env_value(char* const* env, const char* name, size_t name_n) {
    for (; *env; env++)
        if (!strncmp(*env, name, name_n) && (*env)[name_n] == '=') return *env + name_n + 1;
    return NULL;
}

/* Finds the executable for a command name the way execvp does, using PATH from env. */
static int resolve(const char* command, char* const* env, char* out, size_t size) {
    size_t command_n = strlen(command);
    if (!command_n) return ENOENT;
    if (memchr(command, '/', command_n)) {
        if (command_n >= size) return ENAMETOOLONG;
        memcpy(out, command, command_n + 1);
        return 0;
    }
    const char* path = env_value(env, "PATH", 4);
    if (!path) path = "/usr/bin:/bin";
    int found_unexecutable = 0;
    for (;;) {
        const char* end = strchr(path, ':');
        size_t length = end ? (size_t)(end - path) : strlen(path);
        int written = length ? snprintf(out, size, "%.*s/%.*s", (int)length, path, (int)command_n, command)
                             : snprintf(out, size, "./%.*s", (int)command_n, command);
        struct stat info;
        if (written > 0 && (size_t)written < size && stat(out, &info) == 0 && S_ISREG(info.st_mode)) {
            if (access(out, X_OK) == 0) return 0;
            found_unexecutable = 1;
        }
        if (!end) break;
        path = end + 1;
    }
    return found_unexecutable ? EACCES : ENOENT;
}

static int is_scrubbed(const char* entry) {
    return !strncmp(entry, "DYLD_INSERT_LIBRARIES=", 22) || !strncmp(entry, "LD_PRELOAD=", 11);
}

int proc_spawn(char* const argv[], const ProcOptions* options, pid_t* pid) {
    char** scrubbed = NULL;
    char* const* env = options->env;
    if (!env) {
        size_t count = 0;
        while (environ[count]) count++;
        scrubbed = calloc(count + 1, sizeof *scrubbed);
        if (!scrubbed) return ENOMEM;
        size_t kept = 0;
        for (size_t i = 0; i < count; i++)
            if (!is_scrubbed(environ[i])) scrubbed[kept++] = environ[i];
        env = scrubbed;
    }
    char path[PATH_MAX];
    int rc = resolve(argv[0], env, path, sizeof path);
    if (rc == 0) {
        posix_spawn_file_actions_t actions;
        posix_spawnattr_t attributes;
        posix_spawn_file_actions_init(&actions);
        posix_spawnattr_init(&attributes);
        const int wanted[3] = {options->in_fd, options->out_fd, options->err_fd};
        for (int target = 0; target < 3; target++) {
            if (wanted[target] == PROC_INHERIT || wanted[target] == target) {
                /* CLOEXEC_DEFAULT would otherwise close it; a descriptor that is not open is skipped. */
                if (fcntl(target, F_GETFD) != -1) posix_spawn_file_actions_addinherit_np(&actions, target);
            } else {
                posix_spawn_file_actions_adddup2(&actions, wanted[target], target);
            }
        }
        /* The _np form exists on every macOS since 10.15; its replacement needs macOS 26. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (options->cwd) posix_spawn_file_actions_addchdir_np(&actions, options->cwd);
#pragma clang diagnostic pop
        short flags = POSIX_SPAWN_CLOEXEC_DEFAULT; /* nothing but 0, 1 and 2 is inherited */
        if (options->own_process_group) {
            flags |= POSIX_SPAWN_SETPGROUP;
            posix_spawnattr_setpgroup(&attributes, 0);
        }
        posix_spawnattr_setflags(&attributes, flags);
        rc = posix_spawn(pid, path, &actions, &attributes, argv, env);
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attributes);
    }
    free(scrubbed);
    return rc;
}
