#include "ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int shared_fd = -1;
static int shared_kind;
static void* shared_map;
static size_t shared_size;
static char* shared_path;

static size_t kind_size(int kind) {
    return kind == 1 ? sizeof(GatewayIpc) : sizeof(ProxyIpc);
}

static uint32_t kind_magic(int kind) {
    return kind == 1 ? IPC_GATEWAY_MAGIC : IPC_PROXY_MAGIC;
}

static int worker_index(GatewayIpc* state, pid_t pid) {
    for (uint32_t i = 0; i < IPC_WORKERS; i++)
        if (state->worker_pids[i] == pid) return (int)i;
    return -1;
}

static int open_ipc(const char* path, int kind, int create, uint32_t first, uint32_t second) {
    if (shared_fd >= 0) return 0;
    shared_kind = kind;
    shared_size = kind_size(kind);
    int flags = O_RDWR | O_CLOEXEC | (create ? O_CREAT | O_EXCL | O_NOFOLLOW : O_NOFOLLOW);
    shared_fd = open(path, flags, 0600);
    if (shared_fd < 0) return -1;
    if (create && (fchmod(shared_fd, 0600) || ftruncate(shared_fd, (off_t)shared_size))) {
        close(shared_fd);
        shared_fd = -1;
        unlink(path);
        return -1;
    }
    if (!create) {
        struct stat info;
        if (fstat(shared_fd, &info) || (size_t)info.st_size != shared_size) {
            close(shared_fd);
            shared_fd = -1;
            return -1;
        }
    }
    shared_map = mmap(NULL, shared_size, PROT_READ | PROT_WRITE, MAP_SHARED, shared_fd, 0);
    if (shared_map == MAP_FAILED) {
        shared_map = NULL;
        close(shared_fd);
        shared_fd = -1;
        return -1;
    }
    shared_path = strdup(path);
    if (!shared_path) {
        munmap(shared_map, shared_size);
        shared_map = NULL;
        close(shared_fd);
        shared_fd = -1;
        return -1;
    }
    if (create) {
        if (kind == 1) {
            GatewayIpc* state = shared_map;
            state->magic = IPC_GATEWAY_MAGIC;
            state->version = IPC_VERSION;
            state->queue_limit = first;
            state->queue_wait_ms = second;
            state->supervisor = getpid();
        } else {
            ProxyIpc* state = shared_map;
            state->magic = IPC_PROXY_MAGIC;
            state->version = IPC_VERSION;
            state->mapping_limit = first;
            state->supervisor = getpid();
        }
        if (fsync(shared_fd)) {
            free(shared_path);
            shared_path = NULL;
            munmap(shared_map, shared_size);
            shared_map = NULL;
            close(shared_fd);
            shared_fd = -1;
            unlink(path);
            return -1;
        }
    } else {
        uint32_t magic = kind == 1 ? ((GatewayIpc*)shared_map)->magic :
                                     ((ProxyIpc*)shared_map)->magic;
        uint32_t version = kind == 1 ? ((GatewayIpc*)shared_map)->version :
                                       ((ProxyIpc*)shared_map)->version;
        if (magic != kind_magic(kind) || version != IPC_VERSION) {
            munmap(shared_map, shared_size);
            shared_map = NULL;
            free(shared_path);
            shared_path = NULL;
            close(shared_fd);
            shared_fd = -1;
            return -1;
        }
    }
    return 0;
}

int ipc_gateway_create(const char* path, uint32_t queue_limit, uint32_t queue_wait_ms) {
    return open_ipc(path, 1, 1, queue_limit, queue_wait_ms);
}

int ipc_gateway_open(const char* path) {
    return open_ipc(path, 1, 0, 0, 0);
}

int ipc_proxy_create(const char* path, uint32_t mapping_limit) {
    return open_ipc(path, 2, 1, mapping_limit, 0);
}

int ipc_proxy_open(const char* path) {
    return open_ipc(path, 2, 0, 0, 0);
}

void ipc_close(void) {
    if (shared_map) munmap(shared_map, shared_size);
    shared_map = NULL;
    if (shared_fd >= 0) close(shared_fd);
    shared_fd = -1;
    free(shared_path);
    shared_path = NULL;
}

int ipc_fd_value(void) { return shared_fd; }
const char* ipc_path_value(void) { return shared_path; }
GatewayIpc* ipc_gateway(void) { return shared_kind == 1 ? (GatewayIpc*)shared_map : NULL; }
ProxyIpc* ipc_proxy(void) { return shared_kind == 2 ? (ProxyIpc*)shared_map : NULL; }

int ipc_lock(void) {
    while (shared_fd >= 0 && flock(shared_fd, LOCK_EX) != 0) {
        if (errno != EINTR) return -1;
    }
    return shared_fd >= 0 ? 0 : -1;
}

void ipc_unlock(void) {
    if (shared_fd >= 0) flock(shared_fd, LOCK_UN);
}

void ipc_sync(void) {
    if (shared_map) msync(shared_map, shared_size, MS_ASYNC);
}

int ipc_parent_alive(void) {
    pid_t pid = 0;
    if (shared_kind == 1 && shared_map) pid = ((GatewayIpc*)shared_map)->supervisor;
    else if (shared_kind == 2 && shared_map) pid = ((ProxyIpc*)shared_map)->supervisor;
    if (!pid || pid == getpid()) return 1;
    if (!kill(pid, 0)) return 1;
    return errno == EPERM;
}

int ipc_worker_add(pid_t pid, int gateway) {
    if (ipc_lock()) return -1;
    int found = -1;
    if (gateway) {
        GatewayIpc* state = ipc_gateway();
        for (uint32_t i = 0; i < IPC_WORKERS; i++) {
            if (state->worker_pids[i] == pid) {
                found = (int)i;
                break;
            }
            if (found < 0 && !state->worker_pids[i]) found = (int)i;
        }
        if (found >= 0) {
            if (!state->worker_pids[found]) {
                state->worker_pids[found] = pid;
                state->worker_turns[found] = 0;
                state->workers++;
                if (state->workers > state->worker_peak) state->worker_peak = state->workers;
            }
        }
    }
    ipc_unlock();
    return found;
}

void ipc_worker_remove(pid_t pid, int gateway) {
    if (ipc_lock()) return;
    if (gateway) {
        GatewayIpc* state = ipc_gateway();
        int index = worker_index(state, pid);
        if (index >= 0) {
            if (state->worker_turns[index] == 2 && state->turn_waiting)
                state->turn_waiting--;
            else if (state->worker_turns[index] == 1) {
                if (state->turn_handoffs) state->turn_handoffs--;
                else if (state->turn_active && !state->generation_active) state->turn_active--;
            }
            state->worker_turns[index] = 0;
            state->worker_pids[index] = 0;
            if (state->workers) state->workers--;
        }
    }
    ipc_unlock();
}

int ipc_turn_reserve(uint32_t queue_limit, pid_t pid) {
    if (ipc_lock()) return -1;
    GatewayIpc* state = ipc_gateway();
    int active = state && (state->turn_active || state->generation_active);
    int allowed = state && (active ? state->turn_waiting < queue_limit : 1);
    int queued = 0;
    if (allowed) {
        if (active) {
            state->turn_waiting++;
            queued = 1;
        } else state->turn_active = 1;
        int index = worker_index(state, pid);
        if (index >= 0) state->worker_turns[index] = queued ? 2 : 1;
        state->turn_total++;
    } else if (state) {
        state->busy_rejections++;
        state->queue_rejections++;
    }
    ipc_unlock();
    return allowed ? queued : -1;
}

int ipc_turn_started(int queued) {
    if (ipc_lock()) return -1;
    GatewayIpc* state = ipc_gateway();
    if (queued && state->turn_waiting) {
        state->turn_waiting--;
    }
    if (state->turn_active) {
        if (queued) state->turn_handoffs++;
    } else {
        state->turn_active = 1;
    }
    int index = worker_index(state, getpid());
    if (index >= 0) state->worker_turns[index] = 1;
    ipc_unlock();
    return 0;
}

void ipc_turn_finished(int started) {
    if (ipc_lock()) return;
    GatewayIpc* state = ipc_gateway();
    if (started) {
        if (state->turn_handoffs) state->turn_handoffs--;
        else state->turn_active = 0;
    } else if (state->turn_waiting) {
        state->turn_waiting--;
    }
    int index = worker_index(state, getpid());
    if (index >= 0) state->worker_turns[index] = 0;
    ipc_unlock();
}

void ipc_generation_started(void) {
    if (ipc_lock()) return;
    GatewayIpc* state = ipc_gateway();
    state->generation_active = 1;
    state->generations++;
    ipc_unlock();
}

void ipc_generation_finished(void) {
    if (ipc_lock()) return;
    GatewayIpc* state = ipc_gateway();
    state->generation_active = 0;
    int owned = 0;
    for (uint32_t i = 0; i < IPC_WORKERS; i++)
        owned |= state->worker_turns[i] == 1;
    if (!owned) {
        state->turn_active = 0;
        state->turn_handoffs = 0;
    }
    ipc_unlock();
}
