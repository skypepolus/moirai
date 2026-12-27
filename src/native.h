#ifndef MOIRAI_NATIVE_H
#define MOIRAI_NATIVE_H
#include <stddef.h>

/* The gateway's native protocol (moirai/NATIVE_PROTOCOL.md) on a Unix socket: length-prefixed JSON frames, one exchange per
 * connection. moirai/moirai/native.py is the Python gateway's twin; tests/test_native_recorded.py runs the same recorded
 * exchanges against both. The protocol is served beside the HTTP endpoints, and for now by asking them (main.c, host_*)
 * for what they already answer. */

/* Starts a state worker's private native listener on `path` (absolute, at most 103 bytes, in a directory only the
 * user can use): takes the lock <path>.lock, replaces a stale socket, and binds it with mode 0600. */
int native_start(const char* path);
/* Accepts and serves at most one state-worker request. Returns 1 when one completed, 0 on timeout, -1 on failure. */
int native_service(int timeout_ms);
/* Runs the public per-connection multicall worker. fd is the inherited client socket and state_socket is the private
 * listener owned by the state process. */
int native_client_main(int fd, const char* state_socket);
void native_stop(void);

/* ---- implemented in main.c ---- */
typedef void (*HostSink)(void* context, const char* bytes, size_t n);
/* Runs one request as the HTTP handlers do (`target` is the path and query string); the response, status line and headers
 * included, goes to `sink`. `native` marks a native turn: it may seed a new conversation and expect a length. */
void host_request(const char* method, const char* target, const char* body, size_t body_n, int native, HostSink sink,
                  void* context);
const char* host_default_model(void);
int host_model_known(const char* name);
/* Whether a reply of `model` starts inside its reasoning, given the request's `thinking` (-1: not given). */
int host_reasoning_open(const char* model, int thinking);
int host_stopping(void);
/* A reply whose client went away is drained to its end: count it (the metric disconnects_drained). */
void host_note_disconnect(void);
const char* host_ownership_root(void);
#endif
