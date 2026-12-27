#include "supervisor.h"

#include "ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char** environ;

#define MAX_WORKERS IPC_WORKERS

static volatile sig_atomic_t stopping;
static int listener_global = -1;

static void stop_signal(int signal_number) {
    (void)signal_number;
    stopping = 1;
    if (listener_global >= 0) shutdown(listener_global, SHUT_RDWR);
}

static void sleep_ms(int milliseconds) {
    struct timespec delay = {milliseconds / 1000, (long)(milliseconds % 1000) * 1000000L};
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
}

static int private_directory(const char* path) {
    char directory[PATH_MAX];
    if (snprintf(directory, sizeof directory, "%s", path) >= (int)sizeof directory) return -1;
    char* slash = strrchr(directory, '/');
    if (!slash || slash == directory) return -1;
    *slash = 0;
    for (char* current = directory + 1; *current; current++) {
        if (*current != '/') continue;
        *current = 0;
        if (mkdir(directory, 0700) && errno != EEXIST) return -1;
        *current = '/';
    }
    if (mkdir(directory, 0700) && errno != EEXIST) return -1;
    struct stat info;
    if (stat(directory, &info) || !S_ISDIR(info.st_mode) || info.st_uid != geteuid() || (info.st_mode & 077))
        return -1;
    return 0;
}

static int bind_listener(const char* path, int* lock_out) {
    if (private_directory(path)) {
        fprintf(stderr, "moirai: cannot use the private socket directory for %s\n", path);
        return -1;
    }
    char lock_path[PATH_MAX];
    if (snprintf(lock_path, sizeof lock_path, "%s.lock", path) >= (int)sizeof lock_path) return -1;
    int lock = open(lock_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB)) {
        fprintf(stderr, "moirai: another gateway serves %s\n", path);
        if (lock >= 0) close(lock);
        return -1;
    }
    struct stat info;
    if (!lstat(path, &info)) {
        if (!S_ISSOCK(info.st_mode)) {
            fprintf(stderr, "moirai: %s exists and is not a socket\n", path);
            close(lock);
            return -1;
        }
        unlink(path);
    }
    int listener = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listener < 0) {
        close(lock);
        return -1;
    }
    struct sockaddr_un address = {0};
    address.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof address.sun_path) {
        close(listener);
        close(lock);
        errno = ENAMETOOLONG;
        return -1;
    }
    strcpy(address.sun_path, path);
    mode_t mask = umask(0177);
    int bound = bind(listener, (struct sockaddr*)&address, sizeof address);
    umask(mask);
    if (bound || chmod(path, 0600) || listen(listener, IPC_WORKERS)) {
        fprintf(stderr, "moirai: cannot serve %s: %s\n", path, strerror(errno));
        close(listener);
        close(lock);
        unlink(path);
        return -1;
    }
    *lock_out = lock;
    return listener;
}

static int spawn_process(const char* executable, char* const argv[], int inherited_fd, pid_t* pid) {
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    if (posix_spawn_file_actions_init(&actions)) return -1;
    if (posix_spawnattr_init(&attributes)) {
        posix_spawn_file_actions_destroy(&actions);
        return -1;
    }
    if (inherited_fd >= 0) {
        if (posix_spawn_file_actions_adddup2(&actions, inherited_fd, 3)) goto failed;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (posix_spawn_file_actions_addinherit_np(&actions, 3)) goto failed;
#pragma clang diagnostic pop
        if (inherited_fd != 3 && posix_spawn_file_actions_addclose(&actions, inherited_fd)) goto failed;
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (posix_spawn_file_actions_addinherit_np(&actions, STDIN_FILENO)) goto failed;
    if (posix_spawn_file_actions_addinherit_np(&actions, STDOUT_FILENO)) goto failed;
    if (posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO)) goto failed;
#pragma clang diagnostic pop
    short flags = POSIX_SPAWN_CLOEXEC_DEFAULT;
    posix_spawnattr_setflags(&attributes, flags);
    int rc = posix_spawn(pid, executable, &actions, &attributes, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    if (rc) {
        errno = rc;
        return -1;
    }
    return 0;
failed:
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    return -1;
}

static char* companion_path(const char* socket, const char* suffix) {
    char result[PATH_MAX];
    int n = snprintf(result, sizeof result, "%s%s", socket, suffix);
    if (n < 0 || (size_t)n >= sizeof result) return NULL;
    return strdup(result);
}

static char* state_path_for(const char* socket) {
    char directory[PATH_MAX];
    if (snprintf(directory, sizeof directory, "%s", socket) >= (int)sizeof directory) return NULL;
    char* slash = strrchr(directory, '/');
    if (!slash) return NULL;
    *slash = 0;
    uint32_t hash = 2166136261u;
    for (const unsigned char* p = (const unsigned char*)socket; *p; p++)
        hash = (hash ^ *p) * 16777619u;
    char result[PATH_MAX];
    int n = snprintf(result, sizeof result, "%s/moirai-state-%08x.sock", directory, hash);
    if (n < 0 || (size_t)n >= sizeof result) return NULL;
    return strdup(result);
}

static void reap_children(pid_t* children, size_t count) {
    int status;
    for (size_t i = 0; i < count; i++) {
        if (!children[i]) continue;
        pid_t done = waitpid(children[i], &status, WNOHANG);
        if (done == children[i]) {
            ipc_worker_remove(done, 1);
            children[i] = 0;
        }
    }
}

int gateway_supervise(const char* executable, const char* config, const char* public_socket,
                      uint32_t queue_limit, uint32_t queue_wait_ms) {
    char* ipc_path = companion_path(public_socket, ".ipc");
    char* state_socket = state_path_for(public_socket);
    if (!ipc_path || !state_socket) {
        free(ipc_path);
        free(state_socket);
        return -1;
    }
    int public_lock = -1;
    pid_t state_pid = -1;
    int listener = bind_listener(public_socket, &public_lock);
    if (listener < 0) goto fail;
    listener_global = listener;
    int flags = fcntl(listener, F_GETFL, 0);
    if (flags < 0 || fcntl(listener, F_SETFL, flags | O_NONBLOCK)) goto fail_listener;
    unlink(ipc_path);
    if (ipc_gateway_create(ipc_path, queue_limit, queue_wait_ms)) {
        fprintf(stderr, "moirai: cannot create shared control file %s: %s\n", ipc_path, strerror(errno));
        goto fail_listener;
    }
    setenv("MOIRAI_GATEWAY_IPC", ipc_path, 1);

    char* state_argv[] = {
        "er-state-worker", "__moirai-state", "--config", (char*)config,
        "--socket", state_socket, NULL
    };
    if (spawn_process(executable, state_argv, -1, &state_pid)) {
        fprintf(stderr, "moirai: cannot start the state worker: %s\n", strerror(errno));
        goto fail_listener;
    }
    ipc_lock();
    ipc_gateway()->state_worker = state_pid;
    ipc_unlock();
    int state_ready = 0;
    for (int attempt = 0; attempt < 400; attempt++) {
        if (stopping) break;
        struct stat info;
        if (lstat(state_socket, &info) == 0 && S_ISSOCK(info.st_mode)) {
            state_ready = 1;
            break;
        }
        int status;
        if (waitpid(state_pid, &status, WNOHANG) == state_pid) {
            fprintf(stderr, "moirai: state worker exited before startup\n");
            goto fail_listener;
        }
        sleep_ms(50);
    }
    if (!state_ready) {
        fprintf(stderr, "moirai: state worker did not become ready\n");
        goto fail_listener;
    }
    signal(SIGTERM, stop_signal);
    signal(SIGINT, stop_signal);
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "moirai: native protocol on %s (multiprocess)\n", public_socket);

    pid_t children[MAX_WORKERS] = {0};
    while (!stopping) {
        reap_children(children, MAX_WORKERS);
        int status;
        if (waitpid(state_pid, &status, WNOHANG) == state_pid) {
            fprintf(stderr, "moirai: state worker exited unexpectedly\n");
            stopping = 1;
            break;
        }
        struct pollfd descriptor = {listener, POLLIN, 0};
        int ready;
        do ready = poll(&descriptor, 1, 100);
        while (ready < 0 && errno == EINTR && !stopping);
        if (ready <= 0) continue;
        int client = accept(listener, NULL, NULL);
        if (client < 0) continue;
        int client_flags = fcntl(client, F_GETFL, 0);
        if (client_flags < 0 || fcntl(client, F_SETFL, client_flags & ~O_NONBLOCK)) {
            close(client);
            continue;
        }
        size_t slot = MAX_WORKERS;
        for (size_t i = 0; i < MAX_WORKERS; i++) {
            if (!children[i]) {
                slot = i;
                break;
            }
        }
        if (slot == MAX_WORKERS) {
            close(client);
            continue;
        }
        char* child_argv[] = {
            "er-native-client", "__moirai-client", state_socket, NULL
        };
        pid_t child = -1;
        if (spawn_process(executable, child_argv, client, &child)) {
            perror("moirai: cannot spawn native client worker");
            close(client);
            continue;
        }
        close(client);
        children[slot] = child;
        ipc_worker_add(child, 1);
    }
    ipc_lock();
    ipc_gateway()->stop = 1;
    ipc_unlock();
    close(listener);
    listener_global = -1;
    if (kill(state_pid, SIGTERM) && errno != ESRCH) perror("moirai: stop state worker");
    for (size_t i = 0; i < MAX_WORKERS; i++)
        if (children[i] > 0 && kill(children[i], SIGTERM) && errno != ESRCH) {}
    long deadline = (long)time(NULL) + 10;
    for (;;) {
        reap_children(children, MAX_WORKERS);
        int status;
        int state_done = waitpid(state_pid, &status, WNOHANG);
        if (state_done == state_pid) state_pid = -1;
        size_t live = 0;
        for (size_t i = 0; i < MAX_WORKERS; i++) live += children[i] != 0;
        if (state_pid < 0 && !live) break;
        if (time(NULL) >= deadline) {
            if (state_pid > 0) kill(state_pid, SIGKILL);
            for (size_t i = 0; i < MAX_WORKERS; i++)
                if (children[i] > 0) kill(children[i], SIGKILL);
            break;
        }
        sleep_ms(50);
    }
    if (state_pid > 0) {
        while (waitpid(state_pid, NULL, 0) < 0 && errno == EINTR) {}
    }
    for (size_t i = 0; i < MAX_WORKERS; i++)
        if (children[i] > 0)
            while (waitpid(children[i], NULL, 0) < 0 && errno == EINTR) {}
    close(public_lock);
    unlink(public_socket);
    unlink(state_socket);
    ipc_sync();
    ipc_close();
    unlink(ipc_path);
    free(ipc_path);
    free(state_socket);
    return 0;

fail_listener:
    if (state_pid > 0) {
        kill(state_pid, SIGTERM);
        time_t kill_deadline = time(NULL) + 2;
        while (waitpid(state_pid, NULL, WNOHANG) == 0 && time(NULL) < kill_deadline)
            sleep_ms(50);
        if (kill(state_pid, 0) == 0) {
            kill(state_pid, SIGKILL);
            while (waitpid(state_pid, NULL, 0) < 0 && errno == EINTR) {}
        }
    }
    if (listener_global >= 0) close(listener_global);
    listener_global = -1;
    if (public_lock >= 0) close(public_lock);
    unlink(public_socket);
    unlink(state_socket);
fail: {
        int own_shared_file = ipc_fd_value() >= 0;
        ipc_close();
        if (own_shared_file && ipc_path) unlink(ipc_path);
        free(ipc_path);
        free(state_socket);
}
    return 1;
}
