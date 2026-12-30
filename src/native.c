/* The gateway's native protocol (see native.h and moirai/NATIVE_PROTOCOL.md), the C twin of moirai/moirai/native.py.
 *
 * A frame is a 4-byte big-endian length and one JSON object; a connection carries one exchange. Most operations are
 * answered by asking the HTTP handlers (host_request, main.c) and re-serializing their JSON; a `turn` is built into the
 * OpenAI-shaped request the chat handler takes, run with stream on, and the chunks it writes are translated back into typed
 * events (text and reasoning, tool calls, progress, end or error). Events and approvals use their own modules directly. */
#include "native.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "approvals.h"
#include "buf.h"
#include "conversations.h"
#include "events.h"
#include "ipc.h"
#include "json.h"
#include "session_id.h"

#define MAX_FRAME (32u << 20)
#define SOCKET_LIMIT 103
#define MAX_RESULT_BYTES 262144
#define THINK_END "</think>"
#define THINK_END_LEN 8

/* ---- frames ---------------------------------------------------------------------------------------------------- */

typedef struct {
    int fd;
    int dead; /* the client went away: what is left to say is dropped, and the reply is still drained */
} Peer;

static int write_fd(int fd, const void* data, size_t n) {
    const char* p = data;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static void send_buf(Peer* peer, const Buf* body) {
    if (peer->dead || body->n == 0 || body->n > MAX_FRAME) return;
    unsigned char head[4] = {(unsigned char)(body->n >> 24), (unsigned char)(body->n >> 16),
                             (unsigned char)(body->n >> 8), (unsigned char)body->n};
    if (write_fd(peer->fd, head, 4) != 0 || write_fd(peer->fd, body->p, body->n) != 0) peer->dead = 1;
}

static int monotonic_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int)(t.tv_sec * 1000 + t.tv_nsec / 1000000);
}

/* 1: read; 0: the peer closed before the first byte; -1: it closed or failed part way; -2: too slow. */
static int read_exact(int fd, void* out, size_t n, int total_ms) {
    char* p = out;
    size_t got = 0;
    int deadline = monotonic_ms() + total_ms;
    while (got < n) {
        int remaining = deadline - monotonic_ms();
        if (remaining < 0) return -2;
        struct pollfd pfd = {fd, POLLIN, 0};
        int r = poll(&pfd, 1, remaining);
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) return -2;
        if (r < 0) return -1;
        ssize_t k = read(fd, p + got, n - got);
        if (k == 0) return got == 0 ? 0 : -1;
        if (k < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            return -1;
        }
        got += (size_t)k;
    }
    return 1;
}

/* The client sends nothing after its request, so a readable socket is a closed one. */
static int peer_closed(int fd) {
    struct pollfd pfd = {fd, POLLIN, 0};
    if (poll(&pfd, 1, 0) <= 0) return 0;
    char c;
    ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return k == 0 || (k < 0 && errno != EAGAIN && errno != EINTR);
}

/* {"ok":false,"error":{...}} (a unary reply) or {"event":"error","error":{...}} (the end of a stream). `extra` is more JSON
 * members, without braces, or NULL. */
static void send_error(Peer* peer, int stream, const char* code, const char* message, const char* extra) {
    Buf b = {0};
    if (stream) buf_puts(&b, "{\"event\":\"error\",\"error\":{\"code\":");
    else buf_puts(&b, "{\"ok\":false,\"error\":{\"code\":");
    json_put_str(&b, code);
    buf_puts(&b, ",\"message\":");
    json_put_str(&b, message);
    if (extra && *extra) {
        buf_putc(&b, ',');
        buf_puts_dynamic(&b, extra);
    }
    buf_puts(&b, "}}");
    send_buf(peer, &b);
    buf_free(&b);
}

static void send_invalid(Peer* peer, int stream, const char* message, const char* param) {
    Buf extra = {0};
    if (param) {
        buf_puts(&extra, "\"param\":");
        json_put_str(&extra, param);
    }
    send_error(peer, stream, "invalid_request", message, extra.p);
    buf_free(&extra);
}

static void send_text(Peer* peer, const char* json) {
    Buf b = {0};
    buf_puts_dynamic(&b, json);
    send_buf(peer, &b);
    buf_free(&b);
}

/* ---- answers from the HTTP handlers ---------------------------------------------------------------------------- */

typedef struct {
    Buf raw;
} Capture;

static void capture_sink(void* context, const char* p, size_t n) { buf_put(&((Capture*)context)->raw, p, n); }

typedef struct {
    int status;
    const char* body;
    size_t body_n;
} Http;

static int parse_http(const Buf* raw, Http* out) {
    if (!raw->p || raw->n < 12 || strncmp(raw->p, "HTTP/1.1 ", 9)) return 0;
    const char* end = strstr(raw->p, "\r\n\r\n");
    if (!end) return 0;
    out->status = atoi(raw->p + 9);
    out->body = end + 4;
    out->body_n = raw->n - (size_t)(out->body - raw->p);
    return 1;
}

/* An HTTP error response as the native error that names it. `conflict_409`: a 409 is `conflict`, not `conversation_busy`. */
static void send_http_error(Peer* peer, int stream, const Http* http, int conflict_409) {
    JVal* root = json_parse(http->body, http->body_n);
    const JVal* error = json_get(root, "error");
    const char* message = json_str(json_get(error, "message"));
    const char* named = json_str(json_get(error, "code"));
    const char* code = "internal";
    Buf extra = {0};
    if (!message) message = "the gateway failed";
    if (!strncmp(message, "bad request: ", 13)) message += 13;    /* a native error is not an HTTP one */
    if (named && (!strcmp(named, "context_length_exceeded") || !strcmp(named, "invalid_tool_output") ||
                  !strcmp(named, "unsupported") || !strcmp(named, "conflict"))) {
        code = named;
    } else if (http->status == 400 || http->status == 413) {
        code = "invalid_request";
    } else if (http->status == 404) {
        code = "not_found";
    } else if (http->status == 409) {
        code = conflict_409 ? "conflict" : "conversation_busy";
    } else if (http->status == 429) {
        code = "queue_full";
    } else if (http->status == 502) {
        code = "engine_failed";
    } else if (http->status == 503) {
        code = strstr(message, "shutting down") ? "shutting_down" : "busy";
    }
    if (!strcmp(code, "queue_full") || !strcmp(code, "busy")) buf_puts(&extra, "\"retry_after\":1");
    const JVal* messages = json_get(error, "messages");
    if (!strcmp(code, "conflict") && messages && messages->type == J_NUM) buf_printf(&extra, "\"messages\":%ld", (long)messages->num);
    const JVal* approval = json_get(root, "approval");
    if (approval) {
        if (extra.n) buf_putc(&extra, ',');
        buf_puts(&extra, "\"approval\":");
        json_put_value(&extra, approval);
    }
    send_error(peer, stream, code, message, extra.p);
    buf_free(&extra);
    json_free(root);
}

enum { WRAP, WRAP_ANY_STATUS, FIELD_APPROVAL, JUST_OK };

/* Runs an HTTP request and replies with its JSON: its members after "ok":true (WRAP), the whole of it as "approval"
 * (FIELD_APPROVAL), or just {"ok":true}. WRAP_ANY_STATUS also takes a 503 (a model that is not ready is not an error). */
static void ask(Peer* peer, const char* method, const char* target, const char* body, size_t body_n, int mode,
                int conflict_409) {
    Capture cap = {{0}};
    Http http;
    host_request(method, target, body, body_n, 0, capture_sink, &cap);
    if (!parse_http(&cap.raw, &http)) {
        send_error(peer, 0, "internal", "the gateway failed", NULL);
    } else if (http.status == 200 || (mode == WRAP_ANY_STATUS && http.status == 503)) {
        Buf b = {0};
        if (mode == JUST_OK) {
            buf_puts(&b, "{\"ok\":true}");
        } else if (mode == FIELD_APPROVAL) {
            buf_puts(&b, "{\"ok\":true,\"approval\":");
            buf_put(&b, http.body, http.body_n);
            buf_putc(&b, '}');
        } else if (http.body_n > 1 && http.body[0] == '{' && http.body[1] != '}') {
            buf_puts(&b, "{\"ok\":true,");
            buf_put(&b, http.body + 1, http.body_n - 1);
        } else {
            buf_puts(&b, "{\"ok\":true}");
        }
        send_buf(peer, &b);
        buf_free(&b);
    } else {
        send_http_error(peer, 0, &http, conflict_409);
    }
    buf_free(&cap.raw);
}

static int hex_id(const char* s, size_t n) {
    if (n != SESSION_ID_LEN) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isxdigit((unsigned char)s[i])) return 0;
    return 1;
}

/* The request's `id` (16 hexadecimal digits) in capitals; replies with the error and returns 0 when it is not one. */
static int id_field(Peer* peer, const JVal* req, char out[SESSION_ID_LEN + 1]) {
    const JVal* id = json_get(req, "id");
    const char* text = json_str(id);
    if (!text || !hex_id(text, id->len)) {
        send_invalid(peer, 0, "id must be a 16-digit conversation ID", "id");
        return 0;
    }
    for (size_t i = 0; i < SESSION_ID_LEN; i++) out[i] = (char)toupper((unsigned char)text[i]);
    out[SESSION_ID_LEN] = '\0';
    return 1;
}

static void op_hello(Peer* peer) {
    send_text(peer,
              "{\"ok\":true,\"protocol\":[1],\"gateway\":{\"implementation\":\"c\"},\"features\":{\"cancel\":false,"
              "\"history_seed\":true,\"unmanaged_turns\":true,\"events\":true,\"approvals\":true},\"limits\":"
              "{\"frame_bytes\":33554432,\"tool_result_bytes\":262144}}");
}

static void op_models(Peer* peer) {
    Capture cap = {{0}};
    Http http;
    host_request("GET", "/v1/models", "", 0, 0, capture_sink, &cap);
    if (!parse_http(&cap.raw, &http) || http.status != 200) {
        send_error(peer, 0, "internal", "the gateway failed", NULL);
        buf_free(&cap.raw);
        return;
    }
    JVal* root = json_parse(http.body, http.body_n);
    const JVal* data = json_get(root, "data");
    Buf b = {0};
    buf_puts(&b, "{\"ok\":true,\"default\":");
    json_put_str(&b, host_default_model());
    buf_puts(&b, ",\"models\":[");
    for (size_t i = 0; data && data->type == J_ARR && i < data->count; i++) {
        const char* id = json_str(json_get(data->items[i], "id"));
        const JVal* caps = json_get(json_get(data->items[i], "moirai"), "capabilities");
        if (i) buf_putc(&b, ',');
        buf_puts(&b, "{\"id\":");
        json_put_str(&b, id ? id : "");
        buf_puts(&b, ",\"capabilities\":");
        if (caps) json_put_value(&b, caps);
        else buf_puts(&b, "{}");
        buf_putc(&b, '}');
    }
    buf_puts(&b, "]}");
    send_buf(peer, &b);
    buf_free(&b);
    json_free(root);
    buf_free(&cap.raw);
}

static void op_ready(Peer* peer, const JVal* req) {
    const JVal* model = json_get(req, "model");
    if (model && model->type != J_NULL) {
        const char* name = json_str(model);
        if (!name || !host_model_known(name)) {
            Buf message = {0};
            buf_puts(&message, "unknown model: ");
            if (name) buf_puts_dynamic(&message, name);
            send_error(peer, 0, "not_found", message.p, "\"param\":\"model\"");
            buf_free(&message);
            return;
        }
    }
    ask(peer, "GET", "/ready", "", 0, WRAP_ANY_STATUS, 0);
}

static void op_conversation_list(Peer* peer, const JVal* req) {
    const JVal* limit = json_get(req, "limit");
    char target[96] = "/v1/moirai/conversations";
    if (limit && limit->type == J_NUM) snprintf(target, sizeof target, "/v1/moirai/conversations?limit=%d", (int)limit->num);
    ask(peer, "GET", target, "", 0, WRAP, 0);
}

static void op_conversation_get(Peer* peer, const JVal* req) {
    char id[SESSION_ID_LEN + 1], target[96];
    if (!id_field(peer, req, id)) return;
    snprintf(target, sizeof target, "/v1/moirai/conversations/%s", id);
    ask(peer, "GET", target, "", 0, WRAP, 0);
}

static void op_session_action(Peer* peer, const JVal* req, const char* action) {
    char id[SESSION_ID_LEN + 1], target[128];
    if (!id_field(peer, req, id)) return;
    Buf body = {0};
    if (!strcmp(action, "title")) {
        const JVal* title = json_get(req, "title");
        if (!json_str(title)) {
            send_invalid(peer, 0, "title must be a string", "title");
            return;
        }
        buf_puts(&body, "{\"title\":");
        json_put_string(&body, title->str, title->len);
        buf_putc(&body, '}');
    }
    snprintf(target, sizeof target, "/v1/moirai/sessions/%s/%s", id, action);
    ask(peer, "POST", target, body.p ? body.p : "", body.n,
        !strcmp(action, "compact") || !strcmp(action, "fork")
            ? WRAP : JUST_OK, 0);
    buf_free(&body);
}

static void op_approval_decide(Peer* peer, const JVal* req) {
    const JVal* id = json_get(req, "id");
    const char* text = json_str(id);
    if (!text) {
        send_invalid(peer, 0, "id must be a string", "id");
        return;
    }
    if (!hex_id(text, id->len)) {
        send_error(peer, 0, "not_found", "no such approval", NULL);
        return;
    }
    const JVal* decision = json_get(req, "decision");
    const char* choice = json_str(decision);
    const JVal* by = json_get(req, "by");
    const char* who = by ? json_str(by) : "";
    if (by && !who) {
        send_invalid(peer, 0, "by must be a string", "by");
        return;
    }
    Buf approval = {0};
    char err[256] = "";
    int status = approvals_decide(text, choice, who ? who : "", &approval, err, sizeof err);
    if (status) {
        const char* code = status == 400 ? "invalid_request" :
            status == 404 ? "not_found" : status == 409 ? "conflict" : "internal";
        Buf extra = {0};
        if (approval.n) {
            buf_puts(&extra, "\"approval\":");
            buf_put(&extra, approval.p, approval.n);
        }
        send_error(peer, 0, code, err, extra.p);
        buf_free(&extra);
        buf_free(&approval);
        return;
    }
    Buf reply = {0};
    buf_puts(&reply, "{\"ok\":true,\"approval\":");
    buf_put(&reply, approval.p, approval.n);
    buf_putc(&reply, '}');
    send_buf(peer, &reply);
    buf_free(&reply);
    buf_free(&approval);
}

static void op_approval_list(Peer* peer) {
    Buf approvals = {0};
    approvals_list(&approvals);
    if (approvals.n > 1 && approvals.p[0] == '{' && approvals.p[approvals.n - 1] == '}') {
        Buf reply = {0};
        buf_puts(&reply, "{\"ok\":true,");
        buf_put(&reply, approvals.p + 1, approvals.n - 1);
        send_buf(peer, &reply);
        buf_free(&reply);
    } else {
        send_error(peer, 0, "internal", "the approval list is unavailable", NULL);
    }
    buf_free(&approvals);
}

/* ---- events and approvals (their own modules) ------------------------------------------------------------------- */

static void op_events(Peer* peer, const JVal* req) {
    char wanted[SESSION_ID_LEN + 1] = "";
    int filtered = 0;
    const JVal* conversation = json_get(req, "conversation");
    if (conversation && conversation->type != J_NULL) {
        const char* text = json_str(conversation);
        if (!text || !hex_id(text, conversation->len)) {
            send_invalid(peer, 1, "conversation must be a 16-digit conversation ID", "conversation");
            return;
        }
        for (size_t i = 0; i < SESSION_ID_LEN; i++) wanted[i] = (char)toupper((unsigned char)text[i]);
        filtered = 1;
    }
    unsigned long cursor = events_newest();
    send_text(peer, "{\"event\":\"subscribed\"}");
    while (!host_stopping() && !peer->dead) {
        Event event;
        if (events_next(&cursor, filtered ? wanted : NULL, 1000, &event)) {
            Buf b = {0};
            buf_puts(&b, "{\"event\":\"gateway\",");
            buf_puts_dynamic(&b, event.json + 1); /* the event's own object, after its opening brace */
            send_buf(peer, &b);
            buf_free(&b);
            events_free(&event);
        } else if (peer_closed(peer->fd)) {
            return;
        }
    }
}

static void approval_error(Peer* peer, int status, const char* message, const Buf* entry) {
    const char* code = status == 400 ? "invalid_request" : status == 404 ? "not_found" : status == 409 ? "conflict"
                       : status == 429 ? "queue_full" : "internal";
    Buf extra = {0};
    if (entry && entry->n) {
        buf_puts(&extra, "\"approval\":");
        buf_put(&extra, entry->p, entry->n);
    }
    send_error(peer, 1, code, message, extra.p);
    buf_free(&extra);
}

static void op_approval_request(Peer* peer, const JVal* req) {
    Buf entry = {0};
    char err[256] = "";
    int rc = approvals_request(req, &entry, err, sizeof err);
    if (rc != 0) {
        approval_error(peer, rc, err, NULL);
        buf_free(&entry);
        return;
    }
    JVal* parsed = json_parse(entry.p, entry.n);
    const char* id_text = json_str(json_get(parsed, "id"));
    char id[SESSION_ID_LEN + 1] = "";
    if (id_text) snprintf(id, sizeof id, "%s", id_text);
    Buf b = {0};
    buf_puts(&b, "{\"event\":\"pending\",\"approval\":");
    buf_put(&b, entry.p, entry.n);
    buf_putc(&b, '}');
    send_buf(peer, &b);
    buf_free(&b);
    buf_free(&entry);
    json_free(parsed);
    while (!host_stopping() && !peer->dead) {
        Buf now = {0};
        rc = approvals_get(id, 1.0, &now, err, sizeof err);
        if (rc != 0) {
            approval_error(peer, rc, err, NULL);
            buf_free(&now);
            return;
        }
        JVal* state = json_parse(now.p, now.n);
        const char* name = json_str(json_get(state, "state"));
        if (name && strcmp(name, "pending")) {
            Buf out = {0};
            buf_puts(&out, "{\"event\":\"decided\",\"approval\":");
            buf_put(&out, now.p, now.n);
            buf_putc(&out, '}');
            send_buf(peer, &out);
            buf_free(&out);
            json_free(state);
            buf_free(&now);
            return;
        }
        json_free(state);
        buf_free(&now);
        if (peer_closed(peer->fd)) { /* the client went away or answered elsewhere: the question is taken back */
            Buf ignored = {0};
            char ignore_err[128];
            approvals_decide(id, "withdraw", "", &ignored, ignore_err, sizeof ignore_err);
            buf_free(&ignored);
            return;
        }
    }
}

/* ---- a turn ----------------------------------------------------------------------------------------------------- */

typedef struct {
    Peer* peer;
    Buf in;     /* response bytes not yet taken apart */
    Buf failed; /* the body of an error response */
    int head_done, status;
    int managed;
    char conversation[SESSION_ID_LEN + 1];
    char model[256];
    int terminal; /* an end or error frame has been sent */
    int started;  /* the `started` frame has been sent (it waits for the first thing the turn does, see ensure_started) */
    char finish[24];
    int reasoning, done, leading; /* the splitter of the reasoning from the answer */
    int retry;
    Buf held;
    Buf dashboard_reasoning;
    int dashboard_reasoning_at;
} Turn;

/* A managed turn's `started` frame goes out when the turn has begun: the chat handler writes its stream head before it
 * finds out that the conversation cannot take the request (the results of another reply's calls, a busy gateway), and an
 * error of that kind is the whole answer, as it is from the Python gateway, which has not selected the session yet. */
static void ensure_started(Turn* t) {
    if (t->started || !t->managed || t->status != 200) return;
    t->started = 1;
    Buf b = {0};
    buf_puts(&b, "{\"event\":\"started\",\"conversation\":");
    json_put_string(&b, t->conversation, SESSION_ID_LEN);
    buf_puts(&b, ",\"model\":");
    json_put_str(&b, t->model);
    buf_putc(&b, '}');
    send_buf(t->peer, &b);
    buf_free(&b);
}

static void publish_dashboard_reasoning_one(Turn* t) {
    if (!t->dashboard_reasoning.n) return;
    size_t n = events_clip(t->dashboard_reasoning.p, t->dashboard_reasoning.n);
    if (!n) return;
    Buf fields = {0};
    buf_puts(&fields, "\"conversation\":");
    json_put_string(&fields, t->conversation, t->conversation[0] ? SESSION_ID_LEN : 0);
    buf_puts(&fields, ",\"model\":");
    json_put_str(&fields, t->model);
    buf_puts(&fields, ",\"text\":");
    json_put_string(&fields, t->dashboard_reasoning.p, n);
    events_publish("reasoning", t->conversation, fields.p);
    buf_free(&fields);
    t->dashboard_reasoning_at = monotonic_ms();
    memmove(t->dashboard_reasoning.p, t->dashboard_reasoning.p + n,
            t->dashboard_reasoning.n - n);
    t->dashboard_reasoning.n -= n;
    t->dashboard_reasoning.p[t->dashboard_reasoning.n] = '\0';
}

static void flush_dashboard_reasoning(Turn* t) {
    while (t->dashboard_reasoning.n) publish_dashboard_reasoning_one(t);
}

static void emit_text(Turn* t, const char* kind, const char* s, size_t n) {
    ensure_started(t);
    if (!strcmp(kind, "reasoning")) {
        buf_put(&t->dashboard_reasoning, s, n);
        if (!t->dashboard_reasoning_at ||
            monotonic_ms() - t->dashboard_reasoning_at >= EVENTS_REASONING_INTERVAL_MS)
            publish_dashboard_reasoning_one(t);
        while (t->dashboard_reasoning.n >= EVENTS_TEXT_BYTES)
            publish_dashboard_reasoning_one(t);
    } else {
        flush_dashboard_reasoning(t);
    }
    Buf b = {0};
    buf_puts(&b, "{\"event\":");
    json_put_str(&b, kind);
    if (t->retry && !strcmp(kind, "reasoning")) buf_puts(&b, ",\"retry\":true");
    t->retry = 0;
    buf_puts(&b, ",\"text\":");
    json_put_string(&b, s, n);
    buf_putc(&b, '}');
    send_buf(t->peer, &b);
    buf_free(&b);
}

static void answer(Turn* t, const char* s, size_t n) {
    if (t->leading) { /* the blank lines between `</think>` and the answer are neither */
        while (n && *s == '\n') {
            s++;
            n--;
        }
        t->leading = n == 0;
    }
    if (n) emit_text(t, "text", s, n);
}

static void split_feed(Turn* t, const char* s, size_t n) {
    if (t->done) {
        answer(t, s, n);
        return;
    }
    buf_put(&t->held, s, n);
    const char* at = memmem(t->held.p, t->held.n, THINK_END, THINK_END_LEN);
    if (at) {
        size_t before = (size_t)(at - t->held.p), after = t->held.n - before - THINK_END_LEN;
        if (before) emit_text(t, "reasoning", t->held.p, before);
        flush_dashboard_reasoning(t);
        char* rest = str_dup_n(at + THINK_END_LEN, after);
        t->held.n = 0;
        t->done = 1;
        answer(t, rest, after);
        free(rest);
        return;
    }
    /* Only hold a suffix that could start the ASCII marker, never part of a UTF-8 character. */
    size_t keep = t->held.n < THINK_END_LEN ? t->held.n : THINK_END_LEN - 1;
    while (keep && memcmp(t->held.p + t->held.n - keep, THINK_END, keep)) keep--;
    size_t cut = t->held.n - keep;
    if (cut) {
        emit_text(t, "reasoning", t->held.p, cut);
        memmove(t->held.p, t->held.p + cut, keep);
        t->held.n = keep;
        t->held.p[keep] = '\0';
    }
}

static void split_flush(Turn* t) {
    if (!t->done && t->held.n) emit_text(t, "reasoning", t->held.p, t->held.n);
    t->held.n = 0;
    flush_dashboard_reasoning(t);
}

static void emit_progress(Turn* t, const char* members_object) {
    ensure_started(t);
    size_t length = strlen(members_object);
    if (length < 2 ||
        members_object[0] != '{' ||
        members_object[length - 1] != '}') {
        fprintf(stderr, "moirai: invalid progress fields\n");
        return;
    }
    JVal* parsed = json_parse(members_object, length);
    int has_kind = parsed &&
        parsed->type == J_OBJ &&
        json_get(parsed, "kind") != NULL;
    if (!parsed || parsed->type != J_OBJ) {
        fprintf(stderr, "moirai: invalid progress fields\n");
        json_free(parsed);
        return;
    }
    Buf b = {0};
    buf_puts(&b, "{\"event\":\"progress\"");
    if (length > 2) {
        buf_putc(&b, ',');
        buf_put(&b, members_object + 1, length - 2);
    }
    if (!has_kind) buf_puts(&b, ",\"kind\":\"compaction\"");
    buf_putc(&b, '}');
    send_buf(t->peer, &b);
    buf_free(&b);
    json_free(parsed);
}

static void emit_error(Turn* t, const char* code, const char* message) {
    flush_dashboard_reasoning(t);
    send_error(t->peer, 1, code, message, NULL);
    t->terminal = 1;
}

static void handle_chunk(Turn* t, const JVal* root) {
    const JVal* error = json_get(root, "error");
    if (error) {
        const char* message = json_str(json_get(error, "message"));
        const char* code = json_str(json_get(error, "code"));
        int before_start = code && (!strcmp(code, "conversation_busy") || !strcmp(code, "busy") || !strcmp(code, "queue_full"));
        if (!before_start) ensure_started(t);
        emit_error(t, code && (!strcmp(code, "context_length_exceeded") ||
                              !strcmp(code, "invalid_tool_output") || before_start) ? code : "engine_failed",
                   message ? message : "the backend failed while generating");
        return;
    }
    const JVal* choices = json_get(root, "choices");
    const JVal* choice = choices && choices->type == J_ARR && choices->count ? choices->items[0] : NULL;
    const JVal* delta = json_get(choice, "delta");
    if (json_get(delta, "moirai_retry")) {
        split_flush(t);
        t->done = !t->reasoning;
        t->leading = t->reasoning;
        t->retry = 1;
        return;
    }
    const JVal* reasoning = json_get(delta, "reasoning_content");
    if (reasoning && reasoning->type == J_STR && reasoning->len)
        emit_text(t, "reasoning", reasoning->str, reasoning->len);
    if (reasoning && reasoning->type == J_NULL) {
        flush_dashboard_reasoning(t);
        t->leading = 1;
    }
    const char* content = json_str(json_get(delta, "content"));
    if (content && *content) split_feed(t, content, json_get(delta, "content")->len);
    const JVal* calls = json_get(delta, "tool_calls");
    for (size_t i = 0; calls && calls->type == J_ARR && i < calls->count; i++) {
        const JVal* call = calls->items[i];
        const JVal* function = json_get(call, "function");
        const char* name = json_str(json_get(function, "name"));
        const JVal* arguments = json_get(function, "arguments");
        const JVal* index = json_get(call, "index");
        const char* id = json_str(json_get(call, "id"));
        split_flush(t);
        ensure_started(t);
        Buf b = {0};
        buf_printf(&b, "{\"event\":\"tool_call\",\"index\":%ld,\"id\":", index && index->type == J_NUM ? (long)index->num : 0L);
        json_put_str(&b, id ? id : "");
        buf_puts(&b, ",\"name\":");
        json_put_str(&b, name ? name : "");
        buf_puts(&b, ",\"arguments\":");
        JVal* parsed = arguments && arguments->type == J_STR ? json_parse(arguments->str, arguments->len) : NULL;
        if (parsed && parsed->type == J_OBJ) json_put_value(&b, parsed);
        else buf_puts(&b, "{}");
        buf_putc(&b, '}');
        send_buf(t->peer, &b);
        buf_free(&b);
        json_free(parsed);
    }
    const char* finish = json_str(json_get(choice, "finish_reason"));
    if (finish) snprintf(t->finish, sizeof t->finish, "%s", finish);
}

static void handle_event_block(Turn* t, char* block) {
    for (char* line = block; line && *line;) {
        char* next = strchr(line, '\n');
        if (next) *next++ = '\0';
        if (!strncmp(line, ": moirai-progress ", 18)) {
            emit_progress(t, line + 18);
        } else if (!strncmp(line, ": moirai-retract ", 17)) {
            Buf b = {0};
            buf_puts(&b, "{\"event\":\"retract\",\"channel\":");
            json_put_string(&b, line + 17, strlen(line + 17));
            buf_putc(&b, '}');
            send_buf(t->peer, &b);
            buf_free(&b);
        } else if (!strncmp(line, ": moirai-warning ", 17)) {
            JVal* message = json_parse(line + 17, strlen(line + 17));
            if (message && message->type == J_STR && !t->terminal) {
                split_flush(t);
                ensure_started(t);
                Buf b = {0};
                buf_puts(&b, "{\"event\":\"warning\",\"message\":");
                json_put_string(&b, message->str, message->len);
                buf_putc(&b, '}');
                send_buf(t->peer, &b);
                buf_free(&b);
            }
            json_free(message);
        } else if (!strncmp(line, "data: ", 6) && strcmp(line + 6, "[DONE]")) {
            JVal* root = json_parse(line + 6, strlen(line + 6));
            if (root && !t->terminal) handle_chunk(t, root);
            json_free(root);
        }
        line = next;
    }
}

/* Takes the bytes of the chat handler's response: its head (the status, and the conversation in X-Moirai-Session-Id),
 * then server-sent events, or the body of an error. */
static void turn_sink(void* context, const char* p, size_t n) {
    Turn* t = context;
    buf_put(&t->in, p, n);
    if (!t->head_done) {
        char* end = t->in.p ? strstr(t->in.p, "\r\n\r\n") : NULL;
        if (!end) return;
        t->status = atoi(t->in.p + 9);
        const char* header = strcasestr(t->in.p, "\r\nX-Moirai-Session-Id: ");
        if (header && header < end) {
            header += strlen("\r\nX-Moirai-Session-Id: ");
            snprintf(t->conversation, sizeof t->conversation, "%.*s", SESSION_ID_LEN, header);
            t->managed = 1;
        }
        size_t used = (size_t)(end + 4 - t->in.p);
        memmove(t->in.p, t->in.p + used, t->in.n - used);
        t->in.n -= used;
        t->in.p[t->in.n] = '\0';
        t->head_done = 1;
    }
    if (t->status != 200) {
        buf_put(&t->failed, t->in.p, t->in.n);
        t->in.n = 0;
        return;
    }
    char* gap;
    while (t->in.p && (gap = strstr(t->in.p, "\n\n")) != NULL) {
        *gap = '\0';
        handle_event_block(t, t->in.p);
        size_t used = (size_t)(gap + 2 - t->in.p);
        memmove(t->in.p, t->in.p + used, t->in.n - used);
        t->in.n -= used;
        t->in.p[t->in.n] = '\0';
    }
}

/* The messages the conversation's record holds now, or -1. */
static long record_length(const char* id) {
    Buf detail = {0};
    long count = -1;
    if (conversations_get(host_ownership_root(), id, NULL, &detail)) {
        JVal* root = json_parse(detail.p, detail.n);
        const JVal* messages = json_get(root, "messages");
        if (messages && messages->type == J_ARR) count = (long)messages->count;
        json_free(root);
    }
    buf_free(&detail);
    return count;
}

static int put_content(Buf* out, const JVal* content, char* err, size_t errlen) {
    if (!content || content->type == J_NULL) {
        buf_puts(out, "null");
        return 0;
    }
    if (content->type == J_STR) {
        json_put_string(out, content->str, content->len);
        return 0;
    }
    if (content->type != J_ARR) {
        snprintf(err, errlen, "message content must be a string or an array of parts");
        return -1;
    }
    buf_putc(out, '[');
    for (size_t i = 0; i < content->count; i++) {
        const JVal* part = content->items[i];
        const char* kind = json_str(json_get(part, "type"));
        if (i) buf_putc(out, ',');
        if (kind && !strcmp(kind, "text")) {
            const JVal* text = json_get(part, "text");
            buf_puts(out, "{\"type\":\"text\",\"text\":");
            if (text && text->type == J_STR) json_put_string(out, text->str, text->len);
            else buf_puts(out, "null");
            buf_putc(out, '}');
        } else if (kind && (!strcmp(kind, "image") || !strcmp(kind, "video"))) {
            const JVal* url = json_get(part, "url");
            int image = !strcmp(kind, "image");
            buf_puts_dynamic(out, image ? "{\"type\":\"image_url\",\"image_url\":{\"url\":" : "{\"type\":\"video_url\",\"video_url\":{\"url\":");
            if (url && url->type == J_STR) json_put_string(out, url->str, url->len);
            else buf_puts(out, "null");
            buf_puts(out, "}}");
        } else {
            snprintf(err, errlen, "a content part is text, image or video");
            return -1;
        }
    }
    buf_putc(out, ']');
    return 0;
}

/* One native message as an OpenAI-shaped one. -1, with the reason in err, when it is not a message. */
static int put_message(Buf* out, const JVal* m, char* err, size_t errlen) {
    const char* role = json_str(json_get(m, "role"));
    if (!m || m->type != J_OBJ) {
        snprintf(err, errlen, "each message must be an object");
        return -1;
    }
    if (!role || (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "tool"))) {
        snprintf(err, errlen, "unsupported message role: %s", role ? role : "(none)");
        return -1;
    }
    buf_puts(out, "{\"role\":");
    json_put_str(out, role);
    if (!strcmp(role, "tool")) {
        const char* call = json_str(json_get(m, "call"));
        buf_puts(out, ",\"tool_call_id\":");
        json_put_str(out, call ? call : "");
    }
    buf_puts(out, ",\"content\":");
    if (put_content(out, json_get(m, "content"), err, errlen) != 0) return -1;
    const JVal* calls = json_get(m, "tool_calls");
    if (calls && calls->type != J_NULL && !strcmp(role, "assistant")) {
        if (calls->type != J_ARR || !calls->count) {
            snprintf(err, errlen, "tool_calls must be a non-empty array");
            return -1;
        }
        buf_puts(out, ",\"tool_calls\":[");
        for (size_t i = 0; i < calls->count; i++) {
            const JVal* call = calls->items[i];
            const char* name = json_str(json_get(call, "name"));
            const char* id = json_str(json_get(call, "id"));
            const JVal* arguments = json_get(call, "arguments");
            if (!name || !*name) {
                snprintf(err, errlen, "each tool call needs a name");
                return -1;
            }
            if (arguments && arguments->type != J_OBJ) {
                snprintf(err, errlen, "tool call arguments must be an object");
                return -1;
            }
            Buf text = {0};
            if (arguments) json_put_value(&text, arguments);
            else buf_puts(&text, "{}");
            if (i) buf_putc(out, ',');
            buf_puts(out, "{\"id\":");
            json_put_str(out, id ? id : "call_history");
            buf_puts(out, ",\"type\":\"function\",\"function\":{\"name\":");
            json_put_str(out, name);
            buf_puts(out, ",\"arguments\":");
            json_put_string(out, text.p, text.n);
            buf_puts(out, "}}");
            buf_free(&text);
        }
        buf_putc(out, ']');
    }
    buf_putc(out, '}');
    return 0;
}

static void op_turn(Peer* peer, const JVal* req) {
    char err[256] = "";
    const JVal* conv = json_get(req, "conversation");
    const char* conversation = NULL;
    int existing = 0;
    if (conv && conv->type != J_NULL) {
        conversation = json_str(conv);
        if (!conversation || (strcmp(conversation, "new") && !hex_id(conversation, conv->len))) {
            send_invalid(peer, 1, "conversation must be 'new' or a 16-digit conversation ID", "conversation");
            return;
        }
        existing = strcmp(conversation, "new") != 0;
    }
    const JVal* model = json_get(req, "model");
    const char* model_name = NULL;
    if (model && model->type != J_NULL) {
        model_name = json_str(model);
        if (!model_name) {
            send_invalid(peer, 1, "model must be a string", "model");
            return;
        }
    }
    if (existing && !model_name) {
        send_invalid(peer, 1, "a turn of an existing conversation names its model", "model");
        return;
    }
    const JVal* expect = json_get(req, "expect_messages");
    if (expect && expect->type != J_NULL &&
        (expect->type != J_NUM || expect->num < 0 || expect->num != floor(expect->num) || !existing)) {
        send_invalid(peer, 1, "expect_messages is a count, for a turn of an existing conversation", "expect_messages");
        return;
    }
    const JVal* compaction = json_get(req, "compaction");
    if (compaction && compaction->type != J_BOOL) {
        send_invalid(peer, 1, "compaction must be true or false", "compaction");
        return;
    }
    const JVal* stream_tools_text = json_get(req, "stream_tools_text");
    if (stream_tools_text && stream_tools_text->type != J_BOOL) {
        send_invalid(peer, 1, "stream_tools_text must be true or false", "stream_tools_text");
        return;
    }
    const JVal* history = json_get(req, "history");
    if (history && history->type != J_NULL) {
        if (history->type != J_ARR) {
            send_invalid(peer, 1, "history must be an array", "history");
            return;
        }
        if (existing && history->count) {
            send_invalid(peer, 1, "history is for a new conversation or an unmanaged turn", "history");
            return;
        }
    }
    const JVal* input = json_get(req, "input");
    if (!input || input->type != J_OBJ) {
        send_invalid(peer, 1, "input must be a message", "input");
        return;
    }
    const char* input_role = json_str(json_get(input, "role"));
    int results = input_role && !strcmp(input_role, "tool_results");
    if (!results && (!input_role || strcmp(input_role, "user"))) {
        send_invalid(peer, 1, "input is a user message or tool_results", NULL);
        return;
    }
    const JVal* items = json_get(input, "results");
    if (results) {
        if (!items || items->type != J_ARR || !items->count) {
            send_invalid(peer, 1, "tool_results needs a non-empty array of results", NULL);
            return;
        }
        if (conversation && !existing) {
            send_invalid(peer, 1,
                         "the results of tool calls belong to a conversation that made the calls, not to a new one",
                         "input");
            return;
        }
    }
    const JVal* tools = json_get(req, "tools");
    if (tools && tools->type != J_NULL) {
        if (tools->type != J_ARR) {
            send_invalid(peer, 1, "tools must be an array", NULL);
            return;
        }
        for (size_t i = 0; i < tools->count; i++)
            if (tools->items[i]->type != J_OBJ) {
                send_invalid(peer, 1, "each tool must be an object", NULL);
                return;
            }
    }

    Buf body = {0};
    buf_puts(&body, "{\"stream\":true");
    if (model_name) {
        buf_puts(&body, ",\"model\":");
        json_put_str(&body, model_name);
    }
    if (conversation) {
        buf_puts(&body, ",\"moirai_session_id\":");
        json_put_str(&body, conversation);
    }
    if (existing && expect && expect->type == J_NUM) buf_printf(&body, ",\"moirai_expect_messages\":%ld", (long)expect->num);
    if (compaction) {
        buf_puts(&body, ",\"moirai_compaction\":");
        json_put_value(&body, compaction);
    }
    if (stream_tools_text && stream_tools_text->boolean)
        buf_puts(&body, ",\"moirai_stream_tools_text\":true");
    const JVal* thinking = json_get(req, "thinking");
    if (thinking && thinking->type != J_NULL) {
        buf_puts(&body, ",\"enable_thinking\":");
        json_put_value(&body, thinking);
    }
    const JVal* effort = json_get(req, "effort");
    if (effort && effort->type != J_NULL) {
        buf_puts(&body, ",\"reasoning_effort\":");
        json_put_value(&body, effort);
    }
    if (tools && tools->type == J_ARR && tools->count) {
        buf_puts(&body, ",\"tools\":[");
        for (size_t i = 0; i < tools->count; i++) {
            const JVal* tool = tools->items[i];
            const JVal* name = json_get(tool, "name");
            const JVal* description = json_get(tool, "description");
            const JVal* parameters = json_get(tool, "parameters");
            if (i) buf_putc(&body, ',');
            buf_puts(&body, "{\"type\":\"function\",\"function\":{\"name\":");
            if (name) json_put_value(&body, name);
            else buf_puts(&body, "null");
            if (description) {
                buf_puts(&body, ",\"description\":");
                json_put_value(&body, description);
            }
            buf_puts(&body, ",\"parameters\":");
            if (parameters) json_put_value(&body, parameters);
            else buf_puts(&body, "{}");
            buf_puts(&body, "}}");
        }
        buf_putc(&body, ']');
    } else if (tools && tools->type == J_ARR) {
        buf_puts(&body, ",\"tools\":[]");
    }
    buf_puts(&body, ",\"messages\":[");
    int first = 1;
    for (size_t i = 0; history && history->type == J_ARR && i < history->count; i++) {
        if (!first) buf_putc(&body, ',');
        first = 0;
        if (put_message(&body, history->items[i], err, sizeof err) != 0) {
            send_invalid(peer, 1, err, NULL);
            buf_free(&body);
            return;
        }
    }
    if (results) {
        for (size_t i = 0; i < items->count; i++) {
            const JVal* item = items->items[i];
            const char* call = item && item->type == J_OBJ ? json_str(json_get(item, "call")) : NULL;
            const JVal* content = json_get(item, "content");
            if (!call || !content || content->type != J_STR) {
                send_invalid(peer, 1, "each result needs a call and a content string", NULL);
                buf_free(&body);
                return;
            }
            if (content->len > MAX_RESULT_BYTES) {
                send_invalid(peer, 1, "tool result exceeds 256 KiB", NULL);
                buf_free(&body);
                return;
            }
            if (!first) buf_putc(&body, ',');
            first = 0;
            buf_puts(&body, "{\"role\":\"tool\",\"tool_call_id\":");
            json_put_str(&body, call);
            buf_puts(&body, ",\"content\":");
            json_put_string(&body, content->str, content->len);
            buf_putc(&body, '}');
        }
    } else {
        if (!first) buf_putc(&body, ',');
        if (put_message(&body, input, err, sizeof err) != 0) {
            send_invalid(peer, 1, err, NULL);
            buf_free(&body);
            return;
        }
    }
    buf_puts(&body, "]}");

    Turn turn;
    memset(&turn, 0, sizeof turn);
    turn.peer = peer;
    snprintf(turn.model, sizeof turn.model, "%s", model_name ? model_name : host_default_model());
    int thinking_flag = thinking && thinking->type == J_BOOL ? thinking->boolean : -1;
    turn.reasoning = host_reasoning_open(turn.model, thinking_flag);
    turn.done = !turn.reasoning;
    turn.leading = turn.reasoning;

    host_request("POST", "/v1/chat/completions", body.p, body.n, 1, turn_sink, &turn);

    if (!turn.terminal) {
        if (!turn.head_done) {
            send_error(peer, 1, "internal", "the gateway failed", NULL);
        } else if (turn.status != 200) {
            Http http = {turn.status, turn.failed.p ? turn.failed.p : "", turn.failed.n};
            send_http_error(peer, 1, &http, 0);
        } else if (!turn.finish[0]) {
            send_error(peer, 1, "engine_failed", "the reply ended without a finish", NULL);
        } else {
            split_flush(&turn);
            ensure_started(&turn);
            Buf b = {0};
            buf_puts(&b, "{\"event\":\"end\",\"finish\":");
            json_put_str(&b, turn.finish);
            if (turn.managed) {
                buf_puts(&b, ",\"conversation\":");
                json_put_string(&b, turn.conversation, SESSION_ID_LEN);
                long count = record_length(turn.conversation);
                if (count >= 0) buf_printf(&b, ",\"messages\":%ld", count);
            }
            buf_putc(&b, '}');
            send_buf(peer, &b);
            buf_free(&b);
        }
    }
    if (peer->dead) host_note_disconnect();
    flush_dashboard_reasoning(&turn);
    buf_free(&body);
    buf_free(&turn.in);
    buf_free(&turn.failed);
    buf_free(&turn.held);
    buf_free(&turn.dashboard_reasoning);
}

/* ---- a connection ----------------------------------------------------------------------------------------------- */

static int request_wait_ms(void) {
    const char* value = getenv("MOIRAI_NATIVE_REQUEST_WAIT"); /* a test hook, as in the Python gateway */
    double seconds = value && *value ? atof(value) : 10.0;
    return seconds > 0 ? (int)(seconds * 1000) : 10000;
}

static void dispatch(Peer* peer, const JVal* req) {
    const JVal* op = json_get(req, "op");
    const char* name = json_str(op);
    if (!name) {
        send_invalid(peer, 0, "op must be a string", "op");
        return;
    }
    const JVal* version = json_get(req, "v");
    if (strcmp(name, "hello") && !(version && version->type == J_NUM && version->num == 1)) {
        Buf message = {0};
        send_error(peer, 0, "unsupported_version", "this gateway speaks protocol version 1", "\"supported\":[1]");
        buf_free(&message);
        return;
    }
    int stream = !strcmp(name, "turn") || !strcmp(name, "events.subscribe") || !strcmp(name, "approval.request");
    if (!strcmp(name, "hello")) op_hello(peer);
    else if (!strcmp(name, "models")) op_models(peer);
    else if (!strcmp(name, "ready")) op_ready(peer, req);
    else if (!strcmp(name, "metrics")) ask(peer, "GET", "/v1/moirai/metrics", "", 0, WRAP, 0);
    else if (!strcmp(name, "session.current")) ask(peer, "GET", "/v1/moirai/session", "", 0, WRAP, 0);
    else if (!strcmp(name, "conversation.list")) op_conversation_list(peer, req);
    else if (!strcmp(name, "conversation.get")) op_conversation_get(peer, req);
    else if (!strcmp(name, "conversation.title")) op_session_action(peer, req, "title");
    else if (!strcmp(name, "conversation.release")) op_session_action(peer, req, "release");
    else if (!strcmp(name, "conversation.suspend")) op_session_action(peer, req, "suspend");
    else if (!strcmp(name, "conversation.compact")) op_session_action(peer, req, "compact");
    else if (!strcmp(name, "conversation.fork")) op_session_action(peer, req, "fork");
    else if (!strcmp(name, "approval.list")) op_approval_list(peer);
    else if (!strcmp(name, "approval.decide")) op_approval_decide(peer, req);
    else if (!strcmp(name, "turn")) op_turn(peer, req);
    else if (!strcmp(name, "events.subscribe")) op_events(peer, req);
    else if (!strcmp(name, "approval.request")) op_approval_request(peer, req);
    else {
        Buf message = {0};
        buf_puts(&message, "unknown operation: ");
        buf_puts_dynamic(&message, name);
        send_error(peer, stream, "unsupported", message.p, "\"param\":\"op\"");
        buf_free(&message);
    }
}

static void serve_connection(int fd) {
    uid_t uid;
    gid_t gid;
    if (getpeereid(fd, &uid, &gid) != 0 || uid != geteuid()) return; /* only the gateway's own user */
    Peer peer = {fd, 0};
    int wait = request_wait_ms();
    unsigned char head[4];
    int r = read_exact(fd, head, 4, wait);
    if (r == 0 || r == -1) return;
    if (r == -2) {
        send_error(&peer, 0, "timeout", "no request arrived in time", NULL);
        return;
    }
    uint32_t length = ((uint32_t)head[0] << 24) | ((uint32_t)head[1] << 16) | ((uint32_t)head[2] << 8) | head[3];
    if (length == 0 || length > MAX_FRAME) {
        send_error(&peer, 0, "invalid_frame", "a frame is from 1 byte to 32 MiB", NULL);
        return;
    }
    char* text = malloc(length + 1);
    if (!text) return;
    r = read_exact(fd, text, length, wait);
    if (r != 1) {
        if (r == -2) send_error(&peer, 0, "timeout", "no request arrived in time", NULL);
        free(text);
        return;
    }
    text[length] = '\0';
    JVal* req = json_parse(text, length);
    free(text);
    if (!req || req->type != J_OBJ) {
        send_error(&peer, 0, "invalid_frame", "a frame is one UTF-8 JSON object", NULL);
        json_free(req);
        return;
    }
    dispatch(&peer, req);
    json_free(req);
}

static int state_connect(const char* path) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un address = {0};
    address.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof address.sun_path) {
        close(fd);
        errno = ENAMETOOLONG;
        return -1;
    }
    strcpy(address.sun_path, path);
    if (connect(fd, (struct sockaddr*)&address, sizeof address)) {
        close(fd);
        return -1;
    }
    return fd;
}

static void shared_metrics(Peer* peer) {
    GatewayIpc* state = ipc_gateway();
    if (!state) {
        send_error(peer, 0, "internal", "gateway shared state is unavailable", NULL);
        return;
    }
    ipc_lock();
    Buf out = {0};
    buf_printf(&out,
               "{\"ok\":true,\"metrics\":{\"generations_started\":%u,\"active_generations\":%u,"
               "\"busy_rejections\":%u,\"queue_rejections\":%u,\"queue_timeouts\":%u,"
               "\"queued_requests\":%u,\"disconnects_drained\":%u}}",
               state->generations, state->generation_active, state->busy_rejections,
               state->queue_rejections, state->queue_timeouts, state->turn_waiting,
               state->disconnects_drained);
    ipc_unlock();
    send_buf(peer, &out);
    buf_free(&out);
}

static int wait_state_started(int fd, int timeout_ms) {
    int deadline = monotonic_ms() + timeout_ms;
    for (;;) {
        GatewayIpc* state = ipc_gateway();
        if (state && (state->stop || !ipc_parent_alive())) return -2;
        int remaining = deadline - monotonic_ms();
        if (remaining <= 0) return -1;
        struct pollfd descriptor = {fd, POLLIN, 0};
        int ready;
        do ready = poll(&descriptor, 1, remaining);
        while (ready < 0 && errno == EINTR);
        if (ready <= 0) return -1;
        unsigned char marker;
        ssize_t n = read(fd, &marker, 1);
        if (n < 0 && errno == EINTR) continue;
        return n == 1 && marker == 0xa1 ? 1 : -1;
    }
}

static int relay_state(int client, int state) {
    int client_open = 1;
    char buffer[65536];
    for (;;) {
        if (client_open && peer_closed(client)) client_open = 0;
        struct pollfd descriptor = {state, POLLIN, 0};
        int ready;
        do ready = poll(&descriptor, 1, 200);
        while (ready < 0 && errno == EINTR);
        if (ready < 0) return -1;
        if (!ready) continue;
        ssize_t n = read(state, buffer, sizeof buffer);
        if (!n) return client_open ? 0 : 1;
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (client_open && write_fd(client, buffer, (size_t)n)) client_open = 0;
    }
}

int native_client_main(int fd, const char* state_socket) {
    uid_t uid;
    gid_t gid;
    if (getpeereid(fd, &uid, &gid) != 0 || uid != geteuid()) return 0;
    Peer peer = {fd, 0};
    int wait = request_wait_ms();
    unsigned char head[4];
    int r = read_exact(fd, head, 4, wait);
    if (r == 0 || r == -1) return 0;
    if (r == -2) {
        send_error(&peer, 0, "timeout", "no request arrived in time", NULL);
        return 0;
    }
    uint32_t length = ((uint32_t)head[0] << 24) | ((uint32_t)head[1] << 16) |
                      ((uint32_t)head[2] << 8) | head[3];
    if (length == 0 || length > MAX_FRAME) {
        send_error(&peer, 0, "invalid_frame", "a frame is from 1 byte to 32 MiB", NULL);
        return 0;
    }
    char* request = malloc(length + 1);
    if (!request) return 1;
    r = read_exact(fd, request, length, wait);
    if (r != 1) {
        if (r == -2) send_error(&peer, 0, "timeout", "no request arrived in time", NULL);
        free(request);
        return 0;
    }
    request[length] = '\0';
    JVal* parsed = json_parse(request, length);
    if (!parsed || parsed->type != J_OBJ) {
        send_error(&peer, 0, "invalid_frame", "a frame is one UTF-8 JSON object", NULL);
        json_free(parsed);
        free(request);
        return 0;
    }
    const JVal* operation = json_get(parsed, "op");
    const char* op = json_str(operation);
    if (!op) {
        send_invalid(&peer, 0, "op must be a string", "op");
        json_free(parsed);
        free(request);
        return 0;
    }
    if (!strcmp(op, "hello")) {
        op_hello(&peer);
        json_free(parsed);
        free(request);
        return 0;
    }
    if (!strcmp(op, "metrics")) {
        shared_metrics(&peer);
        json_free(parsed);
        free(request);
        return 0;
    }
    GatewayIpc* shared = ipc_gateway();
    if ((!strcmp(op, "ready") || !strcmp(op, "session.current")) && shared) {
        if (shared->turn_active) {
            if (!strcmp(op, "ready")) {
                send_text(&peer, "{\"ok\":true,\"ready\":false,\"status\":\"generating\"}");
                json_free(parsed);
                free(request);
                return 0;
            }
        }
    }
    if (!strcmp(op, "events.subscribe") || !strcmp(op, "approval.request") ||
        !strcmp(op, "approval.list") || !strcmp(op, "approval.decide")) {
        dispatch(&peer, parsed);
        json_free(parsed);
        free(request);
        return 0;
    }
    int turn = !strcmp(op, "turn");
    int started = 0, queued = 0;
    if (turn) {
        queued = shared ? ipc_turn_reserve(shared->queue_limit, getpid()) : -1;
        if (queued < 0) {
            if (json_get(parsed, "conversation"))
                send_error(&peer, 1, "conversation_busy",
                           "the gateway is answering another conversation", "\"retry_after\":1");
            else
                send_error(&peer, 1, "queue_full", "generation queue is full", "\"retry_after\":1");
            json_free(parsed);
            free(request);
            return 0;
        }
    }
    int state = state_connect(state_socket);
    if (state < 0) {
        if (turn) ipc_turn_finished(started);
        send_error(&peer, turn, "shutting_down", "the gateway is unavailable", NULL);
        json_free(parsed);
        free(request);
        return 1;
    }
    int sent = write_fd(state, head, sizeof head) || write_fd(state, request, length);
    json_free(parsed);
    free(request);
    if (sent) {
        close(state);
        if (turn) ipc_turn_finished(started);
        send_error(&peer, turn, "internal", "the gateway request could not be forwarded", NULL);
        return 1;
    }
    int ack = wait_state_started(state, shared && shared->queue_wait_ms ?
                                 (int)shared->queue_wait_ms : 20000);
    if (ack != 1) {
        close(state);
        if (turn) {
            ipc_lock();
            if (ack == -1 && ipc_gateway()) ipc_gateway()->queue_timeouts++;
            ipc_unlock();
            ipc_turn_finished(started);
            send_error(&peer, 1, "busy", "generation queue wait expired", "\"retry_after\":1");
        } else {
            send_error(&peer, 0, "timeout", "the gateway did not accept the request", NULL);
        }
        return ack < 0 ? 0 : 1;
    }
    if (turn) {
        ipc_turn_started(queued);
        started = 1;
    }
    int disconnected = relay_state(fd, state);
    close(state);
    if (turn) ipc_turn_finished(started);
    if (disconnected > 0 && turn) {
        ipc_lock();
        if (ipc_gateway()) ipc_gateway()->disconnects_drained++;
        ipc_unlock();
    }
    return disconnected < 0 ? 1 : 0;
}

/* ---- the socket ------------------------------------------------------------------------------------------------- */

static int listener = -1, lock_fd = -1;
static char bound_path[SOCKET_LIMIT + 8];

static int make_private_directory(char* directory) {
    for (char* slash = directory + 1; *slash; slash++) {
        if (*slash != '/') continue;
        *slash = '\0';
        if (mkdir(directory, 0700) != 0 && errno != EEXIST) {
            *slash = '/';
            return -1;
        }
        *slash = '/';
    }
    if (mkdir(directory, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

int native_start(const char* path) {
    size_t n = strlen(path);
    if (path[0] != '/') {
        fprintf(stderr, "moirai: the socket path must be absolute\n");
        return -1;
    }
    if (n > SOCKET_LIMIT) {
        fprintf(stderr, "moirai: the socket path %s is longer than the %d bytes a Unix socket may have; use a shorter "
                        "MOIRAI_PATH or socket\n", path, SOCKET_LIMIT);
        return -1;
    }
    char directory[SOCKET_LIMIT + 8];
    snprintf(directory, sizeof directory, "%s", path);
    char* slash = strrchr(directory, '/');
    if (slash == directory) slash[1] = '\0';
    else *slash = '\0';
    if (make_private_directory(directory) != 0) {
        fprintf(stderr, "moirai: cannot create %s: %s\n", directory, strerror(errno));
        return -1;
    }
    struct stat info;
    if (stat(directory, &info) != 0 || !S_ISDIR(info.st_mode) || info.st_uid != geteuid() || (info.st_mode & 077)) {
        fprintf(stderr, "moirai: %s must be a directory that only its owner can use (mode 0700)\n", directory);
        return -1;
    }
    char lock_path[SOCKET_LIMIT + 16];
    snprintf(lock_path, sizeof lock_path, "%s.lock", path);
    lock_fd = open(lock_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "moirai: another gateway serves %s\n", path);
        if (lock_fd >= 0) close(lock_fd);
        lock_fd = -1;
        return -1;
    }
    if (lstat(path, &info) == 0) { /* we hold the lock, so what is there is left from a gateway that is gone */
        if (!S_ISSOCK(info.st_mode)) {
            fprintf(stderr, "moirai: %s exists and is not a socket\n", path);
            return -1;
        }
        unlink(path);
    }
    listener = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", path);
    mode_t old = umask(0177);
    int bound = bind(listener, (struct sockaddr*)&addr, sizeof addr);
    umask(old);
    if (bound != 0 || chmod(path, 0600) != 0 || listen(listener, IPC_WORKERS) != 0) {
        fprintf(stderr, "moirai: cannot serve %s: %s\n", path, strerror(errno));
        close(listener);
        listener = -1;
        return -1;
    }
    snprintf(bound_path, sizeof bound_path, "%s", path);
    return 0;
}

int native_service(int timeout_ms) {
    struct pollfd pfd = {listener, POLLIN, 0};
    int ready;
    do ready = poll(&pfd, 1, timeout_ms);
    while (ready < 0 && errno == EINTR);
    if (ready <= 0) return ready < 0 ? -1 : 0;
    int fd = accept(listener, NULL, NULL);
    if (fd < 0) return 0;
    unsigned char accepted = 0xa1;
    if (write_fd(fd, &accepted, 1)) {
        close(fd);
        return 0;
    }
    serve_connection(fd);
    close(fd);
    return 1;
}

void native_stop(void) {
    if (listener >= 0) {
        close(listener);
        listener = -1;
        unlink(bound_path);
    }
    if (lock_fd >= 0) {
        close(lock_fd);
        lock_fd = -1;
    }
}
