/* moirai: OpenAI-compatible HTTP gateway to Moirae sessions (C99 + POSIX). */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "buf.h"
#include "coord.h"
#include "json.h"

#define MAX_HEADER 65536
#define MAX_BODY (8u << 20)

static Coord coord;
static const Model* default_model;
static volatile sig_atomic_t stop_requested;

/* ---- configuration ---------------------------------------------------- */

static char* expand(const char* s) {
    const char* home = getenv("HOME");
    if (s[0] == '~' && (s[1] == '/' || s[1] == '\0') && home) {
        char* r = malloc(strlen(home) + strlen(s));
        strcpy(r, home);
        strcat(r, s + 1);
        return r;
    }
    return strdup(s);
}

static int load_cmd(const JVal* v, Cmd* cmd) {
    if (!v) return 0;
    if (v->type == J_STR) {
        cmd->v = calloc(1, sizeof *cmd->v);
        cmd->v[0] = expand(v->str);
        cmd->n = 1;
        return 1;
    }
    if (v->type != J_ARR || v->count == 0) return 0;
    cmd->v = calloc(v->count, sizeof *cmd->v);
    for (size_t i = 0; i < v->count; i++) {
        if (v->items[i]->type != J_STR) return 0;
        cmd->v[i] = expand(v->items[i]->str);
    }
    cmd->n = (int)v->count;
    return 1;
}

static int load_config(const char* path, char** host, int* port) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "moirai: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    Buf text = {0};
    char tmp[4096];
    size_t n;
    while ((n = fread(tmp, 1, sizeof tmp, f)) > 0) buf_put(&text, tmp, n);
    fclose(f);
    JVal* root = json_parse(text.p ? text.p : "", text.n);
    buf_free(&text);
    const JVal* models = json_get(root, "models");
    if (!root || !models || models->type != J_OBJ || models->count == 0) {
        fprintf(stderr, "moirai: %s: expected an object with a non-empty \"models\"\n", path);
        return -1;
    }
    coord.nmodels = models->count;
    coord.models = calloc(models->count, sizeof *coord.models);
    for (size_t i = 0; i < models->count; i++) {
        const JVal* m = models->items[i];
        Model* out = &coord.models[i];
        out->name = strdup(models->keys[i]);
        if (!load_cmd(json_get(m, "session_create"), &out->create) ||
            !load_cmd(json_get(m, "backend"), &out->backend) ||
            !load_cmd(json_get(m, "input_frontend"), &out->input) ||
            !load_cmd(json_get(m, "output_frontend"), &out->output)) {
            fprintf(stderr, "moirai: model %s needs session_create, backend, input_frontend and "
                            "output_frontend\n", out->name);
            return -1;
        }
        load_cmd(json_get(m, "shutdown"), &out->shutdown);
    }
    const char* def = json_str(json_get(root, "default_model"));
    default_model = &coord.models[0];
    for (size_t i = 0; def && i < coord.nmodels; i++)
        if (strcmp(coord.models[i].name, def) == 0) default_model = &coord.models[i];
    const char* v = json_str(json_get(root, "session_root"));
    coord.root = expand(v ? v : "~/.moirae/session");
    const JVal* t = json_get(root, "ready_timeout");
    coord.ready_ms = (t && t->type == J_NUM ? (int)t->num : 900) * 1000;
    t = json_get(root, "reply_timeout");
    coord.reply_ms = (t && t->type == J_NUM ? (int)t->num : 600) * 1000;
    if (!*host) {
        v = json_str(json_get(root, "host"));
        *host = strdup(v ? v : "127.0.0.1");
    }
    if (!*port) {
        t = json_get(root, "port");
        *port = t && t->type == J_NUM ? (int)t->num : 8080;
    }
    return 0;
}

/* ---- HTTP ------------------------------------------------------------- */

typedef struct {
    int fd;
    int alive;
} Conn;

static void write_all(Conn* c, const char* p, size_t n) {
    while (c->alive && n > 0) {
        ssize_t w = write(c->fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            c->alive = 0;
            return;
        }
        p += w;
        n -= (size_t)w;
    }
}

static const char* const CORS =
    "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

static void respond(Conn* c, int status, const char* reason, const char* ctype, const char* body,
                    size_t n) {
    Buf h = {0};
    buf_printf(&h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n",
               status, reason, ctype, n, CORS);
    write_all(c, h.p, h.n);
    write_all(c, body, n);
    buf_free(&h);
}

static void respond_json(Conn* c, int status, const char* reason, const Buf* body) {
    respond(c, status, reason, "application/json", body->p ? body->p : "", body->n);
}

static void respond_error(Conn* c, int status, const char* reason, const char* message) {
    Buf b = {0};
    buf_puts(&b, "{\"error\":{\"message\":");
    json_put_string(&b, message, strlen(message));
    buf_puts(&b, ",\"type\":\"moirai_error\"}}");
    respond_json(c, status, reason, &b);
    buf_free(&b);
}

static void new_id(char* out, size_t n) {
    static unsigned counter;
    snprintf(out, n, "chatcmpl-%lx%x", (unsigned long)time(NULL), __sync_fetch_and_add(&counter, 1));
}

/* Text pieces of the reply; <think> markers pass so UIs can fold reasoning. */
static int is_think(const char* s, size_t n) {
    return (n == 7 && memcmp(s, "<think>", 7) == 0) || (n == 8 && memcmp(s, "</think>", 8) == 0);
}

typedef struct {
    Conn* conn;
    int stream;
    const char* model;
    char id[48];
    Buf text; /* non-streaming accumulator */
} Reply;

static void sse_chunk(Reply* r, const char* delta_json, const char* finish) {
    Buf b = {0};
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                   "\"model\":",
               r->id, (long)time(NULL));
    json_put_string(&b, r->model, strlen(r->model));
    buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":%s}]}\n\n", delta_json,
               finish ? finish : "null");
    write_all(r->conn, b.p, b.n);
    buf_free(&b);
}

static void on_piece(void* ctx, int is_control, const char* s, size_t n) {
    Reply* r = ctx;
    if (is_control && !is_think(s, n)) return;
    if (!r->stream) {
        buf_put(&r->text, s, n);
        return;
    }
    Buf d = {0};
    buf_puts(&d, "{\"content\":");
    json_put_string(&d, s, n);
    buf_putc(&d, '}');
    sse_chunk(r, d.p, NULL);
    buf_free(&d);
}

/* Returns the text of one message's content: a string, or the text parts. */
static char* message_text(const JVal* content) {
    Buf b = {0};
    if (content && content->type == J_STR) {
        buf_put(&b, content->str, content->len);
    } else if (content && content->type == J_ARR) {
        for (size_t i = 0; i < content->count; i++) {
            const JVal* part = content->items[i];
            const char* type = json_str(json_get(part, "type"));
            const JVal* text = json_get(part, "text");
            if (type && strcmp(type, "text") == 0 && text && text->type == J_STR)
                buf_put(&b, text->str, text->len);
        }
    }
    return b.p ? b.p : strdup("");
}

static void handle_chat(Conn* c, const char* body, size_t n) {
    JVal* req = json_parse(body, n);
    const JVal* messages = json_get(req, "messages");
    if (!req || !messages || messages->type != J_ARR || messages->count == 0) {
        respond_error(c, 400, "Bad Request", "bad request: expected a non-empty messages array");
        json_free(req);
        return;
    }
    const char* last = json_str(json_get(messages->items[messages->count - 1], "role"));
    if (!last || strcmp(last, "user") != 0) {
        respond_error(c, 400, "Bad Request", "bad request: the last message must come from the user");
        json_free(req);
        return;
    }
    char** users = calloc(messages->count, sizeof *users);
    size_t nusers = 0;
    for (size_t i = 0; i < messages->count; i++) {
        const char* role = json_str(json_get(messages->items[i], "role"));
        if (role && strcmp(role, "user") == 0)
            users[nusers++] = message_text(json_get(messages->items[i], "content"));
    }
    const Model* model = default_model;
    const JVal* requested_model = json_get(req, "model");
    if (requested_model) {
        const char* want = json_str(requested_model);
        if (!want) {
            respond_error(c, 400, "Bad Request", "model must be a string");
            for (size_t i = 0; i < nusers; i++) free(users[i]);
            free(users);
            json_free(req);
            return;
        }
        model = NULL;
        for (size_t i = 0; i < coord.nmodels; i++) {
            if (strcmp(coord.models[i].name, want) == 0) {
                model = &coord.models[i];
                break;
            }
        }
        if (!model) {
            Buf message = {0};
            buf_puts(&message, "unknown model: ");
            buf_puts(&message, want);
            respond_error(c, 404, "Not Found", message.p);
            buf_free(&message);
            for (size_t i = 0; i < nusers; i++) free(users[i]);
            free(users);
            json_free(req);
            return;
        }
    }
    const JVal* stream = json_get(req, "stream");

    Reply r = {c, stream && stream->type == J_BOOL && stream->boolean, model->name, {0}, {0}};
    new_id(r.id, sizeof r.id);
    if (r.stream) {
        char head[512];
        int len = snprintf(head, sizeof head,
                           "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                           "Cache-Control: no-cache\r\n%sConnection: close\r\n\r\n", CORS);
        write_all(c, head, (size_t)len);
        sse_chunk(&r, "{\"role\":\"assistant\",\"content\":\"\"}", NULL);
    }
    int end = 0;
    char err[256] = "";
    int rc = coord_generate(&coord, model, users, nusers, on_piece, &r, &end, err, sizeof err);
    if (r.stream) {
        if (rc != 0 || end == 0x18) {
            Buf b = {0};
            buf_puts(&b, "data: {\"error\":{\"message\":");
            const char* m = rc != 0 ? err : "the backend failed while generating";
            json_put_string(&b, m, strlen(m));
            buf_puts(&b, "}}\n\n");
            write_all(c, b.p, b.n);
            buf_free(&b);
        }
        if (rc == 0) sse_chunk(&r, "{}", end == 0x17 ? "\"length\"" : "\"stop\"");
        write_all(c, "data: [DONE]\n\n", 14);
    } else if (rc != 0) {
        respond_error(c, 502, "Bad Gateway", err);
    } else if (end == 0x18) {
        respond_error(c, 502, "Bad Gateway", "the backend failed while generating");
    } else {
        Buf b = {0};
        buf_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", r.id,
                   (long)time(NULL));
        json_put_string(&b, model->name, strlen(model->name));
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        json_put_string(&b, r.text.p ? r.text.p : "", r.text.n);
        buf_printf(&b, "},\"finish_reason\":\"%s\"}]}", end == 0x17 ? "length" : "stop");
        respond_json(c, 200, "OK", &b);
        buf_free(&b);
    }
    buf_free(&r.text);
    for (size_t i = 0; i < nusers; i++) free(users[i]);
    free(users);
    json_free(req);
}

static void handle_models(Conn* c) {
    Buf b = {0};
    buf_puts(&b, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0; i < coord.nmodels; i++) {
        if (i) buf_putc(&b, ',');
        buf_puts(&b, "{\"id\":");
        json_put_string(&b, coord.models[i].name, strlen(coord.models[i].name));
        buf_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"moirae\"}", (long)time(NULL));
    }
    buf_puts(&b, "]}");
    respond_json(c, 200, "OK", &b);
    buf_free(&b);
}

/* Reads one request; returns 0 and the body in *body, or an HTTP status. */
static int read_request(int fd, char* method, size_t mlen, char* path, size_t plen, Buf* in,
                        size_t* body_at, size_t* body_len) {
    size_t head_end = 0;
    char tmp[4096];
    for (;;) {
        if (in->n >= 4) {
            const char* e = strstr(in->p, "\r\n\r\n");
            if (e) {
                head_end = (size_t)(e - in->p) + 4;
                break;
            }
        }
        if (in->n > MAX_HEADER) return 431;
        ssize_t r = read(fd, tmp, sizeof tmp);
        if (r <= 0) return -1;
        buf_put(in, tmp, (size_t)r);
    }
    char* line_end = strstr(in->p, "\r\n");
    char target[1024];
    char proto[16];
    *line_end = '\0';
    if (sscanf(in->p, "%15s %1023s %15s", method, target, proto) != 3) return 400;
    (void)mlen;
    snprintf(path, plen, "%s", target);
    char* q = strchr(path, '?');
    if (q) *q = '\0';
    size_t clen = 0;
    int chunked = 0;
    for (char* h = line_end + 2; h < in->p + head_end - 2;) {
        char* eol = strstr(h, "\r\n");
        *eol = '\0';
        if (strncasecmp(h, "content-length:", 15) == 0) clen = (size_t)strtoull(h + 15, NULL, 10);
        if (strncasecmp(h, "transfer-encoding:", 18) == 0 && strcasestr(h + 18, "chunked")) chunked = 1;
        h = eol + 2;
    }
    if (chunked) return 411;
    if (clen > MAX_BODY) return 413;
    while (in->n < head_end + clen) {
        ssize_t r = read(fd, tmp, sizeof tmp);
        if (r <= 0) return -1;
        buf_put(in, tmp, (size_t)r);
    }
    *body_at = head_end;
    *body_len = clen;
    return 0;
}

static void* serve(void* arg) {
    Conn c = {(int)(intptr_t)arg, 1};
    Buf in = {0};
    char method[16] = "", path[1024] = "";
    size_t at = 0, len = 0;
    int rc = read_request(c.fd, method, sizeof method, path, sizeof path, &in, &at, &len);
    if (rc == 400) respond_error(&c, 400, "Bad Request", "bad request");
    else if (rc == 411) respond_error(&c, 411, "Length Required", "chunked bodies are not supported");
    else if (rc == 413) respond_error(&c, 413, "Payload Too Large", "request too large");
    else if (rc == 431) respond_error(&c, 431, "Request Header Fields Too Large", "headers too large");
    else if (rc == 0) {
        size_t plen = strlen(path);
        while (plen > 1 && path[plen - 1] == '/') path[--plen] = '\0';
        if (strcmp(method, "OPTIONS") == 0) {
            respond(&c, 204, "No Content", "text/plain", "", 0);
        } else if (strcmp(method, "GET") == 0 && (!strcmp(path, "/health") || !strcmp(path, "/"))) {
            Buf b = {0};
            buf_puts(&b, "{\"status\":\"ok\"}");
            respond_json(&c, 200, "OK", &b);
            buf_free(&b);
        } else if (strcmp(method, "GET") == 0 && (!strcmp(path, "/v1/models") || !strcmp(path, "/models"))) {
            handle_models(&c);
        } else if (strcmp(method, "POST") == 0 &&
                   (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"))) {
            handle_chat(&c, in.p + at, len);
        } else {
            respond_error(&c, 404, "Not Found", "not found");
        }
    }
    buf_free(&in);
    close(c.fd);
    return NULL;
}

static void on_signal(int sig) {
    (void)sig;
    stop_requested = 1;
}

int main(int argc, char** argv) {
    const char* config = NULL;
    char* host = NULL;
    int port = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--config") && i + 1 < argc) config = argv[++i];
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = strdup(argv[++i]);
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else {
            fprintf(stderr, "usage: %s --config FILE [--host ADDR] [--port N]\n", argv[0]);
            return 2;
        }
    }
    if (!config) {
        fprintf(stderr, "usage: %s --config FILE [--host ADDR] [--port N]\n", argv[0]);
        return 2;
    }
    pthread_mutex_init(&coord.lock, NULL);
    if (load_config(config, &host, &port) != 0) return 1;

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1 ||
        bind(ls, (struct sockaddr*)&addr, sizeof addr) != 0 || listen(ls, 16) != 0) {
        fprintf(stderr, "moirai: cannot listen on %s:%d: %s\n", host, port, strerror(errno));
        return 1;
    }
    fprintf(stderr, "moirai: listening on http://%s:%d/v1\n", host, port);

    while (!stop_requested) {
        struct pollfd pfd = {ls, POLLIN, 0};
        if (poll(&pfd, 1, 500) <= 0) continue;
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        pthread_t t;
        if (pthread_create(&t, NULL, serve, (void*)(intptr_t)fd) == 0) pthread_detach(t);
        else close(fd);
    }
    close(ls);
    coord_close(&coord);
    return 0;
}
