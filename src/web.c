#define _POSIX_C_SOURCE 200809L
#include "web.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "json.h"

#define WEB_MAX_HEADER_BYTES (16u << 10)
#define WEB_MAX_BODY_BYTES (64u << 10)
#define WEB_CLIENT_TIMEOUT_SECONDS 30
#define WEB_SSE_TIMEOUT_SECONDS 300
#define WEB_SSE_PING_SECONDS 25
#define WEB_SESSION_TTL_SECONDS 3600
#define WEB_SSE_QUEUE_LIMIT (256u << 10)
#define WEB_LOGIN_PAGE \
    "<!DOCTYPE html><html><head><meta charset=\"utf-8\">" \
    "<title>moirai-chat</title>" \
    "<style>body{font-family:system-ui,sans-serif;max-width:32em;margin:4em auto;padding:0 1em}" \
    "input{font-size:1.2em;padding:.4em}.err{color:#b00}</style></head><body>" \
    "<h1>moirai-chat</h1>" \
    "<p>Enter the one-time code shown in the terminal. It expires 10 minutes " \
    "after <code>/web</code> is run and works once.</p>" \
    "<form method=\"post\" action=\"/auth\">" \
    "<input name=\"otp\" inputmode=\"numeric\" autocomplete=\"one-time-code\" " \
    "maxlength=\"6\" size=\"8\" required><button type=\"submit\">Enter</button></form>" \
    "<p class=\"err\">%s</p></body></html>"

static long mono_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return (long)time(NULL);
    return (long)ts.tv_sec;
}

static int random_bytes(unsigned char* out, size_t n) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return -1;
    size_t at = 0;
    while (at < n) {
        ssize_t got = read(fd, out + at, n - at);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            close(fd);
            return -1;
        }
        at += (size_t)got;
    }
    close(fd);
    return 0;
}

static int constant_time_equal(const char* a, const char* b, size_t n) {
    unsigned char diff = 0;
    for (size_t i = 0; i < n; i++) diff |= (unsigned char)(a[i] ^ b[i]);
    return diff == 0;
}

/* Finds a header value (case-insensitive name) in a header block that starts
 * after the request line. Returns NULL when absent. The block is NUL-terminated. */
static const char* header_value(const char* block, const char* name) {
    size_t name_n = strlen(name);
    /* Stop at the blank line ending the headers (or at the NUL): scanning
     * into the body is not just wrong, a body without a newline would
     * dereference NULL on the next line step. */
    const char* limit = strstr(block, "\r\n\r\n");
    if (!limit) limit = block + strlen(block);
    const char* line = block;
    while (line < limit && *line && *line != '\n') {
        const char* colon = memchr(line, ':', (size_t)(limit - line));
        if (colon && (size_t)(colon - line) == name_n &&
            !strncasecmp(line, name, name_n)) {
            /* No in-place NUL: callers re-search the buffer for "\r\n\r\n"
             * and for the body, so it must stay intact. */
            const char* value = colon + 1;
            while (value < limit && (*value == ' ' || *value == '\t')) value++;
            return value;
        }
        const char* nl = memchr(line, '\n', (size_t)(limit - line));
        if (!nl) break;
        line = nl + 1;
    }
    return NULL;
}

static int hex_value(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Decodes one application/x-www-form-urlencoded value into out (NUL-terminated). */
static void url_decode(const char* src, char* out, size_t out_size) {
    size_t at = 0;
    while (*src && at + 1 < out_size) {
        if (*src == '+') {
            out[at++] = ' ';
            src++;
        } else if (src[0] == '%' && hex_value((unsigned char)src[1]) >= 0 &&
                   hex_value((unsigned char)src[2]) >= 0) {
            out[at++] = (char)(hex_value((unsigned char)src[1]) * 16 +
                               hex_value((unsigned char)src[2]));
            src += 3;
        } else {
            out[at++] = *src++;
        }
    }
    out[at] = '\0';
}

static int set_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static void close_client(WebServer* web, size_t index) {
    if (web->clients[index].fd >= 0) close(web->clients[index].fd);
    buf_free(&web->clients[index].in);
    buf_free(&web->clients[index].out);
    memset(&web->clients[index], 0, sizeof web->clients[index]);
    web->clients[index].fd = -1;
}

static void drop_client(WebServer* web, WebClient* client) {
    for (size_t i = 0; i < WEB_MAX_CLIENTS; i++)
        if (&web->clients[i] == client) {
            close_client(web, i);
            return;
        }
}

static void queue_response(WebClient* client, Buf* response) {
    buf_free(&client->out);
    client->out = *response;
    client->out_pos = 0;
    client->state = WEB_CLIENT_WRITE;
}

static void send_response(WebClient* client, int status, const char* reason,
                          const char* content_type, const char* body,
                          const char* extra_headers) {
    Buf response = {0};
    buf_printf(&response, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\n", status, reason, content_type);
    if (extra_headers) buf_puts(&response, extra_headers);
    buf_puts(&response, "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n");
    buf_puts(&response, "Content-Security-Policy: default-src 'self' 'unsafe-inline'\r\n");
    buf_puts(&response, "Connection: close\r\n");
    buf_printf(&response, "Content-Length: %zu\r\n\r\n", strlen(body));
    buf_puts(&response, body);
    queue_response(client, &response);
}

static void send_json_error(WebClient* client, int status, const char* reason,
                            const char* message) {
    Buf body = {0};
    buf_puts(&body, "{\"error\":");
    json_put_str(&body, message);
    buf_putc(&body, '}');
    char* text = str_dup_n(body.p ? body.p : "", body.n);
    buf_free(&body);
    send_response(client, status, reason, "application/json", text, NULL);
    free(text);
}

static int authed(WebServer* web, WebClient* client) {
    const char* cookie = header_value(client->in.p, "Cookie");
    if (!cookie) return 0;
    const char* marker = strstr(cookie, "moirai_web=");
    if (!marker) return 0;
    marker += strlen("moirai_web=");
    const char* end = marker;
    while (*end && *end != ';' && *end != '\r' && *end != '\n') end++;
    size_t n = (size_t)(end - marker);
    if (n != 64) return 0;
    long now = mono_seconds();
    for (size_t i = 0; i < sizeof web->sessions / sizeof web->sessions[0]; i++) {
        if (web->session_expires[i] && web->session_expires[i] <= now)
            web->session_expires[i] = 0;
        if (web->session_expires[i] &&
            constant_time_equal(web->sessions[i], marker, 64)) {
            client->authed = 1;
            return 1;
        }
    }
    return 0;
}
static const char UI_PAGE[] =
    "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
    "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
    "<title>moirai-chat</title>"
    "<style>body{font-family:system-ui,sans-serif;max-width:60em;margin:2em auto;padding:0 1em}"
    "#log{white-space:pre-wrap;border:1px solid #ccc;padding:1em;min-height:20em}"
    ".reasoning{color:#888}.you{font-weight:bold}.model{font-weight:bold}</style></head><body>"
    "<h1>moirai-chat</h1><p id=\"status\">loading...</p>"
    "<p>Sending messages and approving tools are terminal-only in this phase; "
    "this page mirrors the shared conversation.</p>"
    "<button id=\"refresh\" type=\"button\">Refresh history</button>"
    "<div id=\"log\"></div>"
    "<script>"
    "var log=document.getElementById('log');"
    "function add(cls,text){var d=document.createElement('div');"
    "if(cls)d.className=cls;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;}"
    "function loadHistory(){fetch('/api/history').then(function(r){return r.json();})"
    ".then(function(d){log.textContent='';"
    "(d.messages||[]).forEach(function(m){if(m.reasoning)add('reasoning',m.reasoning);"
    "add(m.role==='user'?'you':'model',"
    "(m.role==='user'?'you> ':'model> ')+m.content);});}).catch(function(){});}"
    "function loadState(){fetch('/api/state').then(function(r){return r.json();})"
    ".then(function(d){document.getElementById('status').textContent="
    "'model '+d.model+'  conversation '+(d.session||'(new)')+'  '+(d.busy?'generating...':'idle');})"
    ".catch(function(){});}"
    "document.getElementById('refresh').addEventListener('click',loadHistory);"
    "var src=new EventSource('/api/events');"
    "src.onmessage=function(e){try{var d=JSON.parse(e.data);"
    "add(d.kind==='reasoning'?'reasoning':'model',d.text);}catch(_){}};"
    "loadHistory();loadState();setInterval(loadState,2000);"
    "</script></body></html>";

static void serve_login(WebClient* client, const char* error) {
    Buf page = {0};
    buf_printf(&page, WEB_LOGIN_PAGE, error ? error : "");
    char* text = str_dup_n(page.p ? page.p : "", page.n);
    buf_free(&page);
    send_response(client, 200, "OK", "text/html; charset=utf-8", text, NULL);
    free(text);
}

static void handle_auth(WebServer* web, WebClient* client) {
    /* The body follows the header block; find the first blank line. */
    const char* body = strstr(client->in.p, "\r\n\r\n");
    if (!body) {
        send_json_error(client, 400, "Bad Request", "incomplete request");
        return;
    }
    body += 4;
    const char* field = strstr(body, "otp=");
    if (!field) {
        send_json_error(client, 400, "Bad Request", "missing otp");
        return;
    }
    field += 4;
    const char* end = strchr(field, '&');
    if (!end) end = strchr(field, '\0');
    char raw[32];
    if (!end || (size_t)(end - field) >= sizeof raw) {
        send_json_error(client, 400, "Bad Request", "malformed otp");
        return;
    }
    memcpy(raw, field, (size_t)(end - field));
    raw[(size_t)(end - field)] = '\0';
    char otp[16];
    url_decode(raw, otp, sizeof otp);
    long now = mono_seconds();
    if (!web->otp_active || web->otp_expires <= now) {
        send_response(client, 403, "Forbidden", "text/html; charset=utf-8",
                      "<p>The OTP has expired. Run <code>/web</code> again in the terminal.</p>", NULL);
        return;
    }
    if (strlen(otp) != 6 || !constant_time_equal(otp, web->otp, 6)) {
        web->failed_attempts++;
        if (web->failed_attempts >= WEB_MAX_FAILED_ATTEMPTS) {
            web->otp_active = 0;
            send_response(client, 403, "Forbidden", "text/html; charset=utf-8",
                          "<p>Too many attempts. The OTP was discarded; run <code>/web</code> again.</p>", NULL);
            return;
        }
        serve_login(client, "That code does not match. Try again.");
        client->state = WEB_CLIENT_WRITE; /* serve_login already queued; keep 200, not 401 */
        return;
    }
    /* Single use: consume before issuing the session. */
    web->otp_active = 0;
    unsigned char bytes[32];
    char token[65];
    if (random_bytes(bytes, sizeof bytes)) {
        send_json_error(client, 500, "Internal Server Error", "cannot create a session");
        return;
    }
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof bytes; i++) {
        token[2 * i] = hex[bytes[i] >> 4];
        token[2 * i + 1] = hex[bytes[i] & 15];
    }
    token[64] = '\0';
    size_t slot = sizeof web->sessions / sizeof web->sessions[0];
    for (size_t i = 0; i < slot; i++) {
        if (!web->session_expires[i] || web->session_expires[i] <= now) {
            slot = i;
            break;
        }
    }
    if (slot == sizeof web->sessions / sizeof web->sessions[0]) {
        send_json_error(client, 503, "Service Unavailable", "too many web sessions");
        return;
    }
    snprintf(web->sessions[slot], sizeof web->sessions[slot], "%s", token);
    web->session_expires[slot] = now + WEB_SESSION_TTL_SECONDS;
    Buf extra = {0};
    buf_printf(&extra, "Set-Cookie: moirai_web=%s; HttpOnly; Path=/; SameSite=Lax\r\n", token);
    buf_puts(&extra, "Location: /\r\n");
    char* headers = str_dup_n(extra.p ? extra.p : "", extra.n);
    buf_free(&extra);
    send_response(client, 303, "See Other", "text/html; charset=utf-8", "", headers);
    free(headers);
}

static void dispatch(WebServer* web, WebClient* client) {
    const char* header_end = strstr(client->in.p, "\r\n\r\n");
    if (!header_end) {
        send_json_error(client, 400, "Bad Request", "incomplete headers");
        return;
    }
    char* line_end = strstr(client->in.p, "\r\n");
    if (!line_end || line_end > header_end) {
        send_json_error(client, 400, "Bad Request", "malformed request line");
        return;
    }
    char method[16], target[1024];
    size_t method_n = (size_t)(strchr(client->in.p, ' ') - client->in.p);
    const char* space = strchr(client->in.p, ' ');
    const char* second = space ? strchr(space + 1, ' ') : NULL;
    if (!space || !second || second > line_end || method_n >= sizeof method ||
        (size_t)(second - (space + 1)) >= sizeof target) {
        send_json_error(client, 400, "Bad Request", "malformed request line");
        return;
    }
    memcpy(method, client->in.p, method_n);
    method[method_n] = '\0';
    memcpy(target, space + 1, (size_t)(second - (space + 1)));
    target[(size_t)(second - (space + 1))] = '\0';
    char* path_end = strchr(target, '?');
    if (path_end) *path_end = '\0';
    if (!strcmp(method, "GET") && !strcmp(target, "/") && !authed(web, client)) {
        serve_login(client, NULL);
        return;
    }
    if (!strcmp(method, "POST") && !strcmp(target, "/auth")) {
        handle_auth(web, client);
        return;
    }
    if (!authed(web, client)) {
        send_json_error(client, 401, "Unauthorized", "login with the OTP from the terminal first");
        return;
    }
    if (!strcmp(method, "GET") && !strcmp(target, "/")) {
        send_response(client, 200, "OK", "text/html; charset=utf-8", UI_PAGE, NULL);
        return;
    }
    if (!strcmp(method, "GET") && !strcmp(target, "/api/state")) {
        Buf body = {0};
        web->state(web->ctx, &body);
        char* text = str_dup_n(body.p ? body.p : "{}", body.n);
        buf_free(&body);
        send_response(client, 200, "OK", "application/json", text, NULL);
        free(text);
        return;
    }
    if (!strcmp(method, "GET") && !strcmp(target, "/api/history")) {
        if (web->busy && web->busy(web->ctx)) {
            send_json_error(client, 409, "Conflict", "a turn is in progress");
            return;
        }
        Buf body = {0};
        int status = web->history ? web->history(web->ctx, &body) : 502;
        char* text = str_dup_n(body.p ? body.p : "", body.n);
        buf_free(&body);
        if (status == 200)
            send_response(client, 200, "OK", "application/json", text, NULL);
        else if (status == 404)
            send_response(client, 404, "Not Found", "application/json", text, NULL);
        else
            send_json_error(client, 502, "Bad Gateway", "the gateway did not answer");
        free(text);
        return;
    }
    if (!strcmp(method, "GET") && !strcmp(target, "/api/transcript")) {
        Buf body = {0};
        buf_puts(&body, "[");
        for (size_t i = 0; i < web->transcript_len; i++) {
            if (i) buf_putc(&body, ',');
            buf_puts(&body, "{\"kind\":");
            json_put_str(&body, web->transcript[i].kind);
            buf_puts(&body, ",\"text\":");
            json_put_str(&body, web->transcript[i].text);
            buf_puts(&body, ",\"seq\":");
            buf_printf(&body, "%lu}", web->transcript[i].seq);
        }
        buf_putc(&body, ']');
        char* text = str_dup_n(body.p ? body.p : "[]", body.n);
        buf_free(&body);
        send_response(client, 200, "OK", "application/json", text, NULL);
        free(text);
        return;
    }
    if (!strcmp(method, "GET") && !strcmp(target, "/api/events")) {
        Buf response = {0};
        buf_puts(&response, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n");
        buf_puts(&response, "Cache-Control: no-store\r\nConnection: keep-alive\r\n\r\n");
        buf_puts(&response, "retry: 2000\n\n");
        for (size_t i = 0; i < web->transcript_len; i++) {
            Buf event = {0};
            buf_puts(&event, "{\"kind\":");
            json_put_str(&event, web->transcript[i].kind);
            buf_puts(&event, ",\"text\":");
            json_put_str(&event, web->transcript[i].text);
            buf_puts(&event, ",\"seq\":");
            buf_printf(&event, "%lu}", web->transcript[i].seq);
            buf_puts(&response, "data: ");
            buf_put(&response, event.p ? event.p : "", event.n);
            buf_puts(&response, "\n\n");
            buf_free(&event);
        }
        queue_response(client, &response);
        client->state = WEB_CLIENT_STREAM;
        client->sse = 1;
        return;
    }
    if (!strcmp(method, "GET"))
        send_json_error(client, 404, "Not Found", "no such path");
    else
        send_json_error(client, 405, "Method Not Allowed", "only GET is available in this phase");
}
static int client_read_step(WebServer* web, WebClient* client) {
    char block[4096];
    ssize_t got = read(client->fd, block, sizeof block);
    if (got < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return 0;
        drop_client(web, client);
        return -1;
    }
    if (got == 0) {
        drop_client(web, client);
        return -1;
    }
    client->last_activity = mono_seconds();
    buf_put(&client->in, block, (size_t)got);
    if (client->state == WEB_CLIENT_READ_HEADERS) {
        if (!strstr(client->in.p ? client->in.p : "", "\r\n\r\n")) {
            if (client->in.n > WEB_MAX_HEADER_BYTES) {
                send_json_error(client, 431, "Request Header Fields Too Large", "headers are too large");
            }
            return 0;
        }
        const char* header_end = strstr(client->in.p, "\r\n\r\n");
        const char* line_end = strstr(client->in.p, "\r\n");
        const char* headers = line_end ? line_end + 2 : header_end;
        if (header_value(headers, "Transfer-Encoding")) {
            send_json_error(client, 400, "Bad Request", "chunked bodies are not supported");
            return 0;
        }
        const char* length_text = header_value(headers, "Content-Length");
        long length = length_text ? strtol(length_text, NULL, 10) : 0;
        if (length < 0 || (unsigned long)length > WEB_MAX_BODY_BYTES) {
            send_json_error(client, 413, "Content Too Large", "body is too large");
            return 0;
        }
        if ((size_t)(header_end - client->in.p) + 4 + (size_t)length <= client->in.n) {
            dispatch(web, client);
            return 0;
        }
        client->state = WEB_CLIENT_READ_BODY;
        return 0;
    }
    if (client->state == WEB_CLIENT_READ_BODY) {
        const char* header_end = strstr(client->in.p ? client->in.p : "", "\r\n\r\n");
        const char* line_end = strstr(client->in.p, "\r\n");
        const char* length_text = header_value(line_end ? line_end + 2 : header_end, "Content-Length");
        long length = length_text ? strtol(length_text, NULL, 10) : 0;
        if (header_end && (size_t)(header_end - client->in.p) + 4 + (size_t)length <= client->in.n)
            dispatch(web, client);
        return 0;
    }
    return 0;
}

static int client_write_step(WebServer* web, WebClient* client) {
    if (client->out_pos >= client->out.n) {
        if (client->state == WEB_CLIENT_STREAM) return 0;
        drop_client(web, client);
        return -1;
    }
    ssize_t wrote = write(client->fd, client->out.p + client->out_pos,
                          client->out.n - client->out_pos);
    if (wrote < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return 0;
        drop_client(web, client);
        return -1;
    }
    client->out_pos += (size_t)wrote;
    client->last_activity = mono_seconds();
    if (client->out_pos >= client->out.n && client->state != WEB_CLIENT_STREAM) {
        drop_client(web, client);
        return -1;
    }
    return 0;
}

static void accept_clients(WebServer* web) {
    for (;;) {
        int fd = accept(web->listener, NULL, NULL);
        if (fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return;
            return;
        }
        if (set_nonblock(fd)) {
            close(fd);
            continue;
        }
        for (size_t i = 0; i < WEB_MAX_CLIENTS; i++) {
            if (web->clients[i].fd < 0) {
                long now = mono_seconds();
                web->clients[i].fd = fd;
                web->clients[i].state = WEB_CLIENT_READ_HEADERS;
                web->clients[i].last_activity = now;
                web->clients[i].last_ping = now;
                return;
            }
        }
        close(fd); /* full: drop the connection rather than queue it */
        return;
    }
}

void web_init(WebServer* web) {
    memset(web, 0, sizeof *web);
    web->listener = -1;
    for (size_t i = 0; i < WEB_MAX_CLIENTS; i++) web->clients[i].fd = -1;
}

int web_running(const WebServer* web) {
    return web->running && web->listener >= 0;
}

int web_start(WebServer* web, int port, void* ctx, web_state_fn state,
              web_history_fn history, web_busy_fn busy) {
    if (web_running(web)) {
        errno = EALREADY;
        return -1;
    }
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) return -1;
    int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    struct sockaddr_in address = {0};
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listener, (struct sockaddr*)&address, sizeof address) ||
        listen(listener, WEB_MAX_CLIENTS + 4) || set_nonblock(listener)) {
        int error = errno;
        close(listener);
        errno = error;
        return -1;
    }
    unsigned char bytes[4];
    if (random_bytes(bytes, sizeof bytes)) {
        close(listener);
        errno = ENOSYS;
        return -1;
    }
    unsigned long value = ((unsigned long)bytes[0] << 24) |
                          ((unsigned long)bytes[1] << 16) |
                          ((unsigned long)bytes[2] << 8) | bytes[3];
    snprintf(web->otp, sizeof web->otp, "%06lu", 100000 + (value % 900000));
    web->ctx = ctx;
    web->state = state;
    web->history = history;
    web->busy = busy;
    web->port = port;
    web->listener = listener;
    web->running = 1;
    web->otp_active = 1;
    web->otp_expires = mono_seconds() + WEB_OTP_TTL_SECONDS;
    web->failed_attempts = 0;
    memset(web->sessions, 0, sizeof web->sessions);
    memset(web->session_expires, 0, sizeof web->session_expires);
    return 0;
}

void web_stop(WebServer* web) {
    if (web->listener >= 0) close(web->listener);
    for (size_t i = 0; i < WEB_MAX_CLIENTS; i++)
        if (web->clients[i].fd >= 0) close_client(web, i);
    web->listener = -1;
    web->running = 0;
    web->otp_active = 0;
}

size_t web_collect(WebServer* web, struct pollfd* fds, size_t max) {
    if (!web_running(web)) return 0;
    size_t added = 0;
    if (added < max) {
        fds[added].fd = web->listener;
        fds[added].events = POLLIN;
        fds[added].revents = 0;
        added++;
    }
    for (size_t i = 0; i < WEB_MAX_CLIENTS && added < max; i++) {
        if (web->clients[i].fd < 0) continue;
        short events = POLLIN;
        if (web->clients[i].out_pos < web->clients[i].out.n) events |= POLLOUT;
        fds[added].fd = web->clients[i].fd;
        fds[added].events = events;
        fds[added].revents = 0;
        added++;
    }
    return added;
}

void web_handle(WebServer* web, const struct pollfd* fds, size_t base, size_t count) {
    if (!web_running(web)) return;
    long now = mono_seconds();
    if (web->otp_active && web->otp_expires <= now) web->otp_active = 0;
    for (size_t i = 0; i < WEB_MAX_CLIENTS; i++) {
        if (web->clients[i].fd < 0) continue;
        long timeout = web->clients[i].sse ? WEB_SSE_TIMEOUT_SECONDS : WEB_CLIENT_TIMEOUT_SECONDS;
        if (now - web->clients[i].last_activity > timeout) {
            close_client(web, i);
            continue;
        }
        if (web->clients[i].sse && !web->clients[i].out.n &&
            now - web->clients[i].last_ping >= WEB_SSE_PING_SECONDS) {
            web->clients[i].last_ping = now;
            buf_puts(&web->clients[i].out, ": ping\n\n");
            web->clients[i].out_pos = 0;
        }
    }
    for (size_t j = 0; j < count; j++) {
        const struct pollfd* pfd = &fds[base + j];
        if (pfd->revents & (POLLERR | POLLNVAL)) {
            if (pfd->fd == web->listener) return;
            for (size_t i = 0; i < WEB_MAX_CLIENTS; i++)
                if (web->clients[i].fd == pfd->fd) close_client(web, i);
            continue;
        }
        if (pfd->fd == web->listener) {
            if (pfd->revents & POLLIN) accept_clients(web);
            continue;
        }
        for (size_t i = 0; i < WEB_MAX_CLIENTS; i++) {
            if (web->clients[i].fd != pfd->fd) continue;
            if (pfd->revents & POLLIN) {
                if (web->clients[i].state == WEB_CLIENT_STREAM) {
                    /* A browser may send nothing; a close or error ends it. */
                    char block[16];
                    ssize_t got = read(pfd->fd, block, sizeof block);
                    if (got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK &&
                                     errno != EINTR)) {
                        close_client(web, i);
                        break;
                    }
                } else if (client_read_step(web, &web->clients[i]) < 0) {
                    break;
                }
            }
            if (web->clients[i].fd >= 0 && (pfd->revents & POLLOUT) &&
                client_write_step(web, &web->clients[i]) < 0)
                break;
            break;
        }
    }
}

void web_emit(WebServer* web, const char* kind, const char* text) {
    if (!web_running(web)) return;
    WebTranscriptEvent* event = &web->transcript[web->transcript_len % 256];
    snprintf(event->kind, sizeof event->kind, "%s", kind ? kind : "text");
    size_t n = text ? strlen(text) : 0;
    if (n >= sizeof event->text) n = sizeof event->text - 1;
    memcpy(event->text, text ? text : "", n);
    event->text[n] = '\0';
    event->seq = ++web->next_seq;
    if (web->transcript_len < 256) web->transcript_len++;
    for (size_t i = 0; i < WEB_MAX_CLIENTS; i++) {
        WebClient* client = &web->clients[i];
        if (client->fd < 0 || !client->sse) continue;
        if (client->out.n - client->out_pos > WEB_SSE_QUEUE_LIMIT) continue;
        Buf payload = {0};
        buf_puts(&payload, "data: {\"kind\":");
        json_put_str(&payload, event->kind);
        buf_puts(&payload, ",\"text\":");
        json_put_str(&payload, event->text);
        buf_puts(&payload, ",\"seq\":");
        buf_printf(&payload, "%lu}\n\n", event->seq);
        buf_put(&client->out, payload.p ? payload.p : "", payload.n);
        buf_free(&payload);
        client->last_activity = mono_seconds();
    }
}