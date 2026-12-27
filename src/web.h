#ifndef MOIRAI_WEB_H
#define MOIRAI_WEB_H

#include <poll.h>
#include <stddef.h>

#include "buf.h"

/* A small, single-threaded HTTP server for the chat UI, driven by the caller's
 * poll() loop. It is loopback-only (127.0.0.1), serves one page plus a JSON
 * API and a Server-Sent-Events transcript stream, and never touches the
 * gateway itself: state and history come from callbacks set by chat.c, and
 * live text arrives through web_emit(). Phase 3 is read-only: sending a
 * message or approving a tool still happens on the terminal.
 *
 * Access is gated by a one-time OTP (6 digits, 10-minute expiry, consumed on
 * first successful use, invalidated after 5 failed attempts). A successful
 * login issues an HttpOnly session cookie that lasts until the web UI stops.
 *
 * The caller drives it with web_collect() (append pollfds for this server)
 * followed by web_handle() (process the revents for those fds). web_emit()
 * may be called at any time the loop is between poll() calls. */

typedef void (*web_state_fn)(void* ctx, Buf* out);    /* fills a JSON object body */
typedef int (*web_history_fn)(void* ctx, Buf* out);   /* fills a JSON body; returns HTTP status */
typedef int (*web_busy_fn)(void* ctx);                /* nonzero while a turn is in flight */

#define WEB_MAX_CLIENTS 8
#define WEB_OTP_TTL_SECONDS 600
#define WEB_MAX_FAILED_ATTEMPTS 5

typedef enum {
    WEB_CLIENT_READ_HEADERS = 0,
    WEB_CLIENT_READ_BODY,
    WEB_CLIENT_WRITE,
    WEB_CLIENT_STREAM /* SSE: keep open, append events to out */
} WebClientState;

typedef struct {
    int fd;
    WebClientState state;
    Buf in;       /* request bytes not yet dispatched */
    Buf out;      /* response bytes; out_pos is the next byte to write */
    size_t out_pos;
    int authed;
    int sse;
    long last_activity; /* monotonic seconds */
    long last_ping;
} WebClient;

typedef struct {
    char kind[16];
    char text[4096];
    unsigned long seq;
} WebTranscriptEvent;

typedef struct {
    int running;
    int listener;
    int port;
    void* ctx;
    web_state_fn state;
    web_history_fn history;
    web_busy_fn busy;
    char otp[8]; /* 6 digits + NUL */
    int otp_active;
    long otp_expires; /* monotonic seconds */
    int failed_attempts;
    char sessions[4][65]; /* 32 random bytes, hex */
    long session_expires[4]; /* monotonic seconds; 0 = unused */
    WebClient clients[WEB_MAX_CLIENTS];
    WebTranscriptEvent transcript[256];
    size_t transcript_len;
    unsigned long next_seq;
} WebServer;

void web_init(WebServer* web);
int web_running(const WebServer* web);
/* Binds 127.0.0.1:port (non-blocking) and issues a fresh OTP. 0 on success,
 * -1 with errno set (EADDRINUSE, EACCES, ...). */
int web_start(WebServer* web, int port, void* ctx, web_state_fn state,
              web_history_fn history, web_busy_fn busy);
void web_stop(WebServer* web);
/* Appends pollfds for the listener and every live client. Returns the number
 * of fds added (0 when not running). */
size_t web_collect(WebServer* web, struct pollfd* fds, size_t max);
/* Processes revents for the fds added by the matching web_collect() call at
 * fds[base .. base + count). Also enforces OTP expiry and client timeouts. */
void web_handle(WebServer* web, const struct pollfd* fds, size_t base, size_t count);
/* Records one transcript event and queues it to every SSE client. */
void web_emit(WebServer* web, const char* kind, const char* text);

#endif