/*
 * moirai-clock: the time, for models that have no clock, served over MCP stdio.
 *
 * One read-only tool, `clock`, with the operations now (the current date and time, in the local time zone or a
 * named one) and convert (a time of one zone as a time of another). It keeps no state and takes no
 * configuration: any model with MCP orchestration can use it, with or without wake-ups.
 *
 * A time zone is an IANA name such as Asia/Seoul, UTC, or "local" (the gateway host's); the name must be
 * a file of the system's zoneinfo directory, so nothing else reaches the TZ variable.
 */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "buf.h"
#include "json.h"
#include "timeutil.h"

#define MAX_LINE (1024 * 1024)
#define SERVER_NAME "moirai-clock"
#define SERVER_VERSION "1.0.0"
#define ZONEINFO "/usr/share/zoneinfo/"

static char* original_zone; /* the TZ the process started with, or NULL when it had none */

static void set_error(char* err, size_t size, const char* message) { snprintf(err, size, "%s", message); }

static int valid_zone_name(const char* name, size_t n) {
    if (!n || n > 64 || name[0] == '/' || name[0] == '.') return 0;
    for (size_t i = 0; i < n; i++) {
        const char c = name[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '+' ||
              c == '-' || c == '/'))
            return 0;
        if (c == '/' && (i + 1 == n || name[i + 1] == '/')) return 0;
    }
    return 1;
}

/* Makes the zone the process's own: "local" restores what it started with. Returns 0, or -1 with err set. */
static int use_zone(const char* name, size_t n, char* err, size_t size) {
    if (!name || (n == 5 && !memcmp(name, "local", 5))) {
        if (original_zone) setenv("TZ", original_zone, 1);
        else unsetenv("TZ");
        tzset();
        return 0;
    }
    char path[128];
    struct stat info;
    if (!valid_zone_name(name, n) || snprintf(path, sizeof path, ZONEINFO "%.*s", (int)n, name) >= (int)sizeof path ||
        stat(path, &info) || !S_ISREG(info.st_mode)) {
        snprintf(err, size, "unknown time zone; use an IANA name such as Asia/Seoul, America/Chicago or UTC");
        return -1;
    }
    char zone[72];
    snprintf(zone, sizeof zone, "%.*s", (int)n, name);
    setenv("TZ", zone, 1);
    tzset();
    return 0;
}

/* The time as the tool reports it, in the zone in force. */
static void put_time(Buf* out, double when, const char* zone) {
    char text[40], weekday[16], abbreviation[16];
    format_time(when, text, sizeof text);
    time_t t = (time_t)floor(when);
    struct tm local;
    localtime_r(&t, &local);
    strftime(weekday, sizeof weekday, "%A", &local);
    strftime(abbreviation, sizeof abbreviation, "%Z", &local);
    buf_printf(out, "{\"time\":\"%s\",\"weekday\":\"%s\",\"zone\":", text, weekday);
    json_put_string(out, zone, strlen(zone));
    buf_puts(out, ",\"abbreviation\":");
    json_put_string(out, abbreviation, strlen(abbreviation));
    buf_putc(out, '}');
}

static int op_now(const JVal* zone, Buf* out, char* err, size_t size) {
    const char* name = zone ? zone->str : "local";
    if (use_zone(zone ? zone->str : NULL, zone ? zone->len : 0, err, size)) return -1;
    const double now = (double)time(NULL);
    buf_puts(out, "{\"now\":");
    put_time(out, now, name);
    buf_printf(out, ",\"epoch\":%lld}", (long long)now);
    return 0;
}

static int op_convert(const JVal* when, const JVal* from, const JVal* to, Buf* out, char* err, size_t size) {
    if (!when || when->type != J_STR || !to) {
        set_error(err, size, "convert needs time (YYYY-MM-DDTHH:MM[:SS], or with Z or +HH:MM) and to");
        return -1;
    }
    double seconds;
    if (use_zone(from ? from->str : NULL, from ? from->len : 0, err, size)) return -1;
    if (strlen(when->str) != when->len || parse_time(when->str, &seconds)) {
        set_error(err, size, "time must look like 2026-11-29T07:30 or 2026-11-29T07:30:00-06:00");
        return -1;
    }
    buf_puts(out, "{\"from\":");
    put_time(out, seconds, from ? from->str : "local");
    if (use_zone(to->str, to->len, err, size)) return -1;
    buf_puts(out, ",\"to\":");
    put_time(out, seconds, to->str);
    buf_putc(out, '}');
    return 0;
}

/* ---- MCP ---- */

static const char TOOL[] =
    "{\"name\":\"clock\","
    "\"description\":\"The current date and time, and time zone conversion. now gives the current local time, date "
    "and weekday, or those of `timezone`. convert gives the time `time` (in the zone `from`, local by default, "
    "unless it carries an offset) as a time in the zone `to`.\","
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{"
    "\"operation\":{\"type\":\"string\",\"enum\":[\"now\",\"convert\"]},"
    "\"timezone\":{\"type\":\"string\",\"description\":\"For now: an IANA name such as Asia/Seoul, or local\"},"
    "\"time\":{\"type\":\"string\",\"description\":\"For convert: YYYY-MM-DDTHH:MM[:SS], or with Z or +HH:MM\"},"
    "\"from\":{\"type\":\"string\",\"description\":\"For convert: the zone of time, local by default\"},"
    "\"to\":{\"type\":\"string\",\"description\":\"For convert: the zone to give it in\"}},"
    "\"required\":[\"operation\"],\"additionalProperties\":false},"
    "\"annotations\":{\"readOnlyHint\":true,\"destructiveHint\":false,\"idempotentHint\":true,"
    "\"openWorldHint\":false}}";

static const char* const PROTOCOLS[] = {"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"};

static void send_message(const Buf* body) {
    fwrite(body->p, 1, body->n, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

static void reply(const JVal* id, const char* result_json) {
    Buf out = {0};
    buf_puts(&out, "{\"jsonrpc\":\"2.0\",\"id\":");
    if (id) json_put_value(&out, id);
    else buf_puts(&out, "null");
    buf_puts(&out, ",\"result\":");
    buf_puts(&out, result_json);
    buf_putc(&out, '}');
    send_message(&out);
    buf_free(&out);
}

static void reply_error(const JVal* id, int code, const char* message, size_t message_n) {
    Buf out = {0};
    buf_puts(&out, "{\"jsonrpc\":\"2.0\",\"id\":");
    if (id) json_put_value(&out, id);
    else buf_puts(&out, "null");
    buf_printf(&out, ",\"error\":{\"code\":%d,\"message\":", code);
    json_put_string(&out, message, message_n);
    buf_puts(&out, "}}");
    send_message(&out);
    buf_free(&out);
}

static void tool_result(const JVal* id, const char* structured, size_t structured_n, const char* error) {
    Buf out = {0};
    const char* text = structured ? structured : error;
    buf_puts(&out, "{\"content\":[{\"type\":\"text\",\"text\":");
    json_put_string(&out, text, structured ? structured_n : strlen(text));
    buf_putc(&out, '}');
    buf_putc(&out, ']');
    if (structured) {
        buf_puts(&out, ",\"structuredContent\":");
        buf_put(&out, structured, structured_n);
    }
    buf_puts(&out, structured ? ",\"isError\":false}" : ",\"isError\":true}");
    reply(id, out.p);
    buf_free(&out);
}

static void call_tool(const JVal* id, const JVal* params) {
    const JVal* name = params ? json_get(params, "name") : NULL;
    if (!name || name->type != J_STR || strcmp(name->str, "clock")) {
        reply_error(id, -32602, LIT("unknown tool"));
        return;
    }
    const JVal* arguments = json_get(params, "arguments");
    if (!arguments || arguments->type != J_OBJ) {
        tool_result(id, NULL, 0, "arguments must be an object");
        return;
    }
    const JVal *operation = NULL, *timezone = NULL, *when = NULL, *from = NULL, *to = NULL;
    for (size_t i = 0; i < arguments->count; i++) {
        const char* key = arguments->keys[i];
        const JVal* value = arguments->items[i];
        if (value->type != J_STR) {
            tool_result(id, NULL, 0, "arguments must be operation, timezone, time, from and to strings");
            return;
        }
        if (!strcmp(key, "operation")) operation = value;
        else if (!strcmp(key, "timezone")) timezone = value;
        else if (!strcmp(key, "time")) when = value;
        else if (!strcmp(key, "from")) from = value;
        else if (!strcmp(key, "to")) to = value;
        else {
            tool_result(id, NULL, 0, "arguments must be operation, timezone, time, from and to strings");
            return;
        }
    }
    char err[256] = "";
    Buf out = {0};
    int rc;
    if (!operation) {
        tool_result(id, NULL, 0, "operation is required");
        return;
    }
    if (!strcmp(operation->str, "now")) rc = op_now(timezone, &out, err, sizeof err);
    else if (!strcmp(operation->str, "convert")) rc = op_convert(when, from, to, &out, err, sizeof err);
    else {
        rc = -1;
        set_error(err, sizeof err, "operation must be one of: now, convert");
    }
    tool_result(id, rc == 0 ? out.p : NULL, out.n, err);
    buf_free(&out);
}

static void initialize(const JVal* id, const JVal* params) {
    const JVal* requested = params ? json_get(params, "protocolVersion") : NULL;
    if (!requested || requested->type != J_STR) {
        reply_error(id, -32602, LIT("initialize requires a protocolVersion"));
        return;
    }
    const char* version = PROTOCOLS[0];
    for (size_t i = 0; i < sizeof PROTOCOLS / sizeof *PROTOCOLS; i++)
        if (!strcmp(requested->str, PROTOCOLS[i])) version = PROTOCOLS[i];
    Buf out = {0};
    buf_printf(&out, "{\"protocolVersion\":\"%s\",\"capabilities\":{\"tools\":{\"listChanged\":false}},"
                     "\"serverInfo\":{\"name\":\"" SERVER_NAME "\",\"version\":\"" SERVER_VERSION "\"},"
                     "\"instructions\":",
               version);
    json_put_string(&out, LIT("A clock: the current time and date, and time zone conversion. You have no clock of "
                              "your own, so ask it whenever the time matters."));
    buf_putc(&out, '}');
    reply(id, out.p);
    buf_free(&out);
}

static void handle(const char* line, size_t length) {
    JVal* message = json_parse(line, length);
    if (!message) {
        reply_error(NULL, -32700, LIT("parse error"));
        return;
    }
    const JVal* id = json_get(message, "id");
    const JVal* method = json_get(message, "method");
    if (message->type != J_OBJ || (id && id->type != J_STR && id->type != J_NUM)) {
        reply_error(NULL, -32600, LIT("invalid request"));
    } else if (!method || method->type != J_STR) {
        if (id && !json_get(message, "result") && !json_get(message, "error"))
            reply_error(id, -32600, LIT("invalid request"));
    } else if (id) {
        const JVal* params = json_get(message, "params");
        if (!strcmp(method->str, "initialize")) initialize(id, params);
        else if (!strcmp(method->str, "ping")) reply(id, "{}");
        else if (!strcmp(method->str, "tools/list")) {
            Buf out = {0};
            buf_puts(&out, "{\"tools\":[");
            buf_puts(&out, TOOL);
            buf_puts(&out, "]}");
            reply(id, out.p);
            buf_free(&out);
        } else if (!strcmp(method->str, "tools/call")) call_tool(id, params);
        else reply_error(id, -32601, LIT("method not found"));
    }
    json_free(message);
}

static int read_line(Buf* line, int* too_long) {
    line->n = 0;
    if (line->p) line->p[0] = '\0';
    *too_long = 0;
    int c, any = 0;
    while ((c = getc_unlocked(stdin)) != EOF) {
        any = 1;
        if (c == '\n') return 1;
        if (line->n < MAX_LINE) buf_putc(line, c);
        else *too_long = 1;
    }
    return any;
}

int main(int argc, char** argv) {
    if (argc != 1) {
        fprintf(stderr, "usage: %s (no options)\n", argv[0]);
        return 2;
    }
    const char* zone = getenv("TZ");
    original_zone = zone ? strdup(zone) : NULL;
    tzset();
    signal(SIGPIPE, SIG_IGN);
    Buf line = {0};
    int too_long;
    while (read_line(&line, &too_long)) {
        size_t length = line.n;
        while (length && (line.p[length - 1] == '\r' || line.p[length - 1] == ' ')) length--;
        if (too_long) reply_error(NULL, -32600, LIT("message is too large"));
        else if (length) handle(line.p, length);
    }
    buf_free(&line);
    return 0;
}
