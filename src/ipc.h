#ifndef MOIRAI_IPC_H
#define MOIRAI_IPC_H

#include <stdint.h>
#include <sys/types.h>

#define IPC_GATEWAY_MAGIC 0x4d4f4952u
#define IPC_PROXY_MAGIC 0x4d504958u
#define IPC_VERSION 1u
#define IPC_WORKERS 256u
#define IPC_EVENTS 256u
#define IPC_EVENT_JSON_BYTES 262144u
#define IPC_APPROVALS 256u
#define IPC_APPROVAL_TEXT_BYTES 8001u
#define IPC_PROXY_MAPPINGS 1024u
#define IPC_PROXY_RUNNING 64u

typedef struct {
    uint64_t sequence;
    char type[32];
    char conversation[17];
    uint32_t json_n;
    char json[IPC_EVENT_JSON_BYTES];
} IpcEvent;

typedef struct {
    uint32_t used;
    char id[17], conversation[17], tool[65], by[65];
    char summary[2001], detail[IPC_APPROVAL_TEXT_BYTES];
    int can_suspend, state;
    double polled, decided;
} IpcApproval;

typedef struct {
    uint32_t magic, version, stop, ready;
    pid_t supervisor, state_worker;
    uint32_t queue_limit, queue_wait_ms, workers, worker_peak;
    uint32_t turn_active, turn_waiting, turn_handoffs, turn_total;
    uint32_t generation_active;
    uint32_t generations, busy_rejections, queue_rejections, queue_timeouts;
    uint32_t disconnects_drained;
    uint64_t event_sequence, next_call;
    pid_t worker_pids[IPC_WORKERS];
    uint32_t worker_turns[IPC_WORKERS]; /* 0 none, 1 active, 2 queued */
    IpcEvent events[IPC_EVENTS];
    IpcApproval approvals[IPC_APPROVALS];
} GatewayIpc;

typedef struct {
    uint32_t used;
    char key[65];
    char conversation[17];
    int messages;
} IpcProxyKnown;

typedef struct {
    uint32_t magic, version, stop, ready, warned;
    pid_t supervisor;
    uint32_t workers, worker_peak, attempts, n_running;
    uint32_t mapping_limit, known_count;
    char opened[17];
    char default_model[256];
    char running[IPC_PROXY_RUNNING][17];
    IpcProxyKnown known[IPC_PROXY_MAPPINGS];
} ProxyIpc;

int ipc_gateway_create(const char* path, uint32_t queue_limit, uint32_t queue_wait_ms);
int ipc_gateway_open(const char* path);
int ipc_proxy_create(const char* path, uint32_t mapping_limit);
int ipc_proxy_open(const char* path);
void ipc_close(void);
int ipc_fd_value(void);
const char* ipc_path_value(void);

GatewayIpc* ipc_gateway(void);
ProxyIpc* ipc_proxy(void);
int ipc_lock(void);
void ipc_unlock(void);
void ipc_sync(void);
int ipc_parent_alive(void);

int ipc_worker_add(pid_t pid, int gateway);
void ipc_worker_remove(pid_t pid, int gateway);
/* 0: starts now, 1: queued, -1: refused. */
int ipc_turn_reserve(uint32_t queue_limit, pid_t pid);
int ipc_turn_started(int queued);
void ipc_turn_finished(int started);
void ipc_generation_started(void);
void ipc_generation_finished(void);

#endif
