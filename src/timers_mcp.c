/*
 * moirai-timers: timers and alarms that wake the model, served over MCP stdio.
 *
 * Two tools, `timer` (set, list, cancel) and `alarm` (set, list, cancel, now). A wake-up is a note the model
 * leaves for itself; when it is due the gateway (not this program, which runs only while a tool call does)
 * adds it to the conversation as a message and lets the model answer it. This program only keeps the schedule.
 *
 * The gateway starts it with the context of the conversation making the call, in the environment:
 *   MOIRAI_WAKE_STATE         the schedule's file (required; the gateway reads and updates the same one)
 *   MOIRAI_WAKE_CONVERSATION  the managed conversation's 16-digit ID (required: no conversation, no wake-up)
 *   MOIRAI_WAKE_MAX_PER_DAY   wake-ups a day, counted over the last 24 hours (default 20)
 *   MOIRAI_WAKE_MODEL         the model of the conversation, kept with the wake-up (the gateway wakes that model)
 *   MOIRAI_WAKE_TURN          set to 1 while the model is answering a wake-up: it cannot arm another
 *
 * Limits that are not configurable: one pending wake-up for a conversation, a note of 500 characters, a due
 * time 1 second to 7 days away, 1,000 entries in the file.
 *
 * File format (JSON, mode 0600, guarded by an flock on <file>.lock; every writer rewrites the whole file):
 *   {"version":1,"entries":[{"id":"w1a2b3c4d","kind":"timer"|"alarm","conversation":"<16 hex>","created":<epoch>,
 *     "due":<epoch>,"note":"...","model":"..." (optional),"state":"pending"|"fired"|"cancelled"|"dropped","finished":<epoch, if not pending>}]}
 * Entries that finished more than 24 hours ago are dropped when the file is written.
 */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "buf.h"
#include "json.h"

#define DEFAULT_PER_DAY 20
#define CEILING_PER_DAY 1000
#define MAX_NOTE_CHARS 500
#define MIN_SECONDS 1
#define MAX_SECONDS (7 * 24 * 3600)
#define MAX_ENTRIES 1000
#define DAY_SECONDS (24 * 3600)
#define MAX_LINE (1024 * 1024)
#define MAX_STATE_BYTES (4 * 1024 * 1024)
#define SERVER_NAME "moirai-timers"
#define SERVER_VERSION "1.0.0"

#define INVALID_STATE "the wake-up schedule is invalid"
#define NOT_PRIVATE "the wake-up schedule must be a private file owned by the current user"

typedef struct {
    char id[24];
    int alarm; /* 1 for an alarm, 0 for a timer */
    char conversation[17];
    double created, due, finished;
    char* note;
    size_t note_n;
    char model[129];
    char state[12]; /* pending, fired, cancelled or dropped */
} Entry;

typedef struct {
    Entry* items;
    size_t count;
} State;

static char state_path[PATH_MAX], lock_path[PATH_MAX + 8], state_directory[PATH_MAX];
static char conversation[17], wake_model[129];
static size_t max_per_day = DEFAULT_PER_DAY;
static int wake_turn;

static void set_error(char* err, size_t size, const char* message) { snprintf(err, size, "%s", message); }

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static int require_private(const struct stat* info) {
    return S_ISREG(info->st_mode) && info->st_uid == getuid() && !(info->st_mode & 077);
}

static int make_directories(const char* path) {
    char* copy = strdup(path);
    for (char* p = copy + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(copy, 0700) && errno != EEXIST) {
            free(copy);
            return -1;
        }
        *p = '/';
    }
    int rc = mkdir(copy, 0700) && errno != EEXIST ? -1 : 0;
    free(copy);
    return rc;
}

static int lock_state(char* err, size_t size) {
    if (make_directories(state_directory)) {
        snprintf(err, size, "cannot create %s: %s", state_directory, strerror(errno));
        return -1;
    }
    int fd = open(lock_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    struct stat info;
    if (fd < 0 || fstat(fd, &info) || !require_private(&info)) {
        if (fd >= 0) close(fd);
        set_error(err, size, NOT_PRIVATE);
        return -1;
    }
    if (flock(fd, LOCK_EX)) {
        close(fd);
        set_error(err, size, "cannot lock the wake-up schedule");
        return -1;
    }
    return fd;
}

static void state_free(State* state) {
    for (size_t i = 0; i < state->count; i++) free(state->items[i].note);
    free(state->items);
    memset(state, 0, sizeof *state);
}

static int valid_id(const char* text, size_t n) {
    if (n < 2 || n > 20 || text[0] != 'w') return 0;
    for (size_t i = 1; i < n; i++)
        if (!((text[i] >= '0' && text[i] <= '9') || (text[i] >= 'a' && text[i] <= 'f'))) return 0;
    return 1;
}

static int valid_conversation(const char* text, size_t n) {
    if (n != 16) return 0;
    for (size_t i = 0; i < n; i++)
        if (!((text[i] >= '0' && text[i] <= '9') || (text[i] >= 'A' && text[i] <= 'F'))) return 0;
    return 1;
}

/* A model name: 1 to 128 printable ASCII characters. */
static int valid_model(const char* text, size_t n) {
    if (!n || n > 128) return 0;
    for (size_t i = 0; i < n; i++)
        if ((unsigned char)text[i] < 0x20 || (unsigned char)text[i] > 0x7E) return 0;
    return 1;
}

static int is_number(const JVal* v) { return v && v->type == J_NUM && isfinite(v->num); }

/* The number of characters of a UTF-8 text without NUL bytes, or -1. */
static int utf8_chars(const char* s, size_t n, size_t* chars) {
    size_t count = 0;
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        size_t len = c == 0 ? 0 : c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!len || i + len > n) return -1;
        for (size_t k = 1; k < len; k++)
            if (((unsigned char)s[i + k] & 0xC0) != 0x80) return -1;
        i += len;
        count++;
    }
    *chars = count;
    return 0;
}

/* Reads the file, drops the entries that finished more than a day ago. */
static int load_state(State* state, char* err, size_t size) {
    memset(state, 0, sizeof *state);
    int fd = open(state_path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        set_error(err, size, NOT_PRIVATE);
        return -1;
    }
    struct stat info;
    if (fstat(fd, &info) || !require_private(&info) || info.st_size > MAX_STATE_BYTES) {
        close(fd);
        set_error(err, size, info.st_size > MAX_STATE_BYTES ? INVALID_STATE : NOT_PRIVATE);
        return -1;
    }
    Buf text = {0};
    char block[16384];
    ssize_t n;
    while ((n = read(fd, block, sizeof block)) > 0) buf_put(&text, block, (size_t)n);
    close(fd);
    JVal* root = n == 0 && text.p ? json_parse(text.p, text.n) : NULL;
    buf_free(&text);
    const JVal* entries = root && root->type == J_OBJ ? json_get(root, "entries") : NULL;
    int ok = entries && entries->type == J_ARR && entries->count <= MAX_ENTRIES;
    const double now = now_seconds();
    for (size_t i = 0; ok && i < entries->count; i++) {
        const JVal* e = entries->items[i];
        const JVal* id = e && e->type == J_OBJ ? json_get(e, "id") : NULL;
        const JVal* kind = id ? json_get(e, "kind") : NULL;
        const JVal* owner = kind ? json_get(e, "conversation") : NULL;
        const JVal* created = owner ? json_get(e, "created") : NULL;
        const JVal* due = created ? json_get(e, "due") : NULL;
        const JVal* note = due ? json_get(e, "note") : NULL;
        const JVal* status = note ? json_get(e, "state") : NULL;
        const JVal* finished = status ? json_get(e, "finished") : NULL;
        const JVal* model = e && e->type == J_OBJ ? json_get(e, "model") : NULL;
        size_t chars;
        ok = id && id->type == J_STR && valid_id(id->str, id->len) && kind->type == J_STR &&
             (!strcmp(kind->str, "timer") || !strcmp(kind->str, "alarm")) && owner->type == J_STR &&
             valid_conversation(owner->str, owner->len) && is_number(created) && is_number(due) &&
             note->type == J_STR && utf8_chars(note->str, note->len, &chars) == 0 && chars <= MAX_NOTE_CHARS &&
             status->type == J_STR && strlen(status->str) < sizeof ((Entry*)0)->state &&
             (!strcmp(status->str, "pending") || !strcmp(status->str, "fired") ||
              !strcmp(status->str, "cancelled") || !strcmp(status->str, "dropped")) &&
             (!strcmp(status->str, "pending") || is_number(finished)) &&
             (!model || (model->type == J_STR && valid_model(model->str, model->len)));
        if (!ok) break;
        if (strcmp(status->str, "pending") && now - finished->num > DAY_SECONDS) continue;
        state->items = realloc(state->items, (state->count + 1) * sizeof *state->items);
        Entry* entry = &state->items[state->count++];
        memset(entry, 0, sizeof *entry);
        snprintf(entry->id, sizeof entry->id, "%s", id->str);
        entry->alarm = !strcmp(kind->str, "alarm");
        snprintf(entry->conversation, sizeof entry->conversation, "%s", owner->str);
        entry->created = created->num;
        entry->due = due->num;
        entry->note = str_dup_n(note->str, note->len);
        entry->note_n = note->len;
        snprintf(entry->state, sizeof entry->state, "%s", status->str);
        entry->finished = is_number(finished) ? finished->num : 0;
        if (model) snprintf(entry->model, sizeof entry->model, "%s", model->str);
    }
    json_free(root);
    if (!ok) {
        state_free(state);
        set_error(err, size, INVALID_STATE);
        return -1;
    }
    return 0;
}

static int save_state(const State* state, char* err, size_t size) {
    Buf out = {0};
    buf_puts(&out, "{\"version\":1,\"entries\":[");
    for (size_t i = 0; i < state->count; i++) {
        const Entry* e = &state->items[i];
        if (i) buf_putc(&out, ',');
        buf_printf(&out, "{\"id\":\"%s\",\"kind\":\"%s\",\"conversation\":\"%s\",\"created\":%.17g,\"due\":%.17g,"
                         "\"note\":",
                   e->id, e->alarm ? "alarm" : "timer", e->conversation, e->created, e->due);
        json_put_string(&out, e->note, e->note_n);
        if (e->model[0]) {
            buf_puts(&out, ",\"model\":");
            json_put_string(&out, e->model, strlen(e->model));
        }
        buf_printf(&out, ",\"state\":\"%s\"", e->state);
        if (strcmp(e->state, "pending")) buf_printf(&out, ",\"finished\":%.17g", e->finished);
        buf_putc(&out, '}');
    }
    buf_puts(&out, "]}");
    char temporary[PATH_MAX + 16];
    snprintf(temporary, sizeof temporary, "%s.XXXXXX", state_path);
    int fd = mkstemp(temporary);
    int ok = fd >= 0;
    if (ok) {
        size_t sent = 0;
        while (ok && sent < out.n) {
            ssize_t n = write(fd, out.p + sent, out.n - sent);
            if (n <= 0) ok = 0;
            else sent += (size_t)n;
        }
        ok = ok && fchmod(fd, 0600) == 0 && fsync(fd) == 0;
        ok = close(fd) == 0 && ok;
        ok = ok && rename(temporary, state_path) == 0;
        if (!ok) unlink(temporary);
    }
    buf_free(&out);
    if (!ok) snprintf(err, size, "cannot write the wake-up schedule: %s", strerror(errno));
    return ok ? 0 : -1;
}

/* ---- time ---- */

#include "timeutil.h"

/* ---- operations; each writes a JSON object to out, or a message to err ---- */

static void put_entry(Buf* out, const Entry* e, double now) {
    char due[40];
    format_time(e->due, due, sizeof due);
    buf_printf(out, "{\"id\":\"%s\",\"kind\":\"%s\",\"due\":\"%s\",\"in_seconds\":%lld,\"note\":", e->id,
               e->alarm ? "alarm" : "timer", due, (long long)ceil(e->due - now));
    json_put_string(out, e->note, e->note_n);
    buf_putc(out, '}');
}

static Entry* pending_of(State* state) {
    for (size_t i = 0; i < state->count; i++)
        if (!strcmp(state->items[i].state, "pending") && !strcmp(state->items[i].conversation, conversation))
            return &state->items[i];
    return NULL;
}

/* Wake-ups armed in the last 24 hours, whatever became of them but a cancellation. */
static size_t used_today(const State* state, double now) {
    size_t used = 0;
    for (size_t i = 0; i < state->count; i++)
        if (strcmp(state->items[i].state, "cancelled") && now - state->items[i].created < DAY_SECONDS) used++;
    return used;
}

static int op_set(int alarm, const JVal* seconds, const JVal* at, const JVal* note, Buf* out, char* err, size_t size) {
    if (!*conversation) {
        set_error(err, size, "timers and alarms need a managed conversation to wake");
        return -1;
    }
    if (wake_turn) {
        set_error(err, size, "a wake-up cannot be armed while a wake-up is being answered");
        return -1;
    }
    const double now = now_seconds();
    double due;
    if (alarm) {
        if (!at || at->type != J_STR || strlen(at->str) != at->len) {
            set_error(err, size, "at is required: YYYY-MM-DDTHH:MM[:SS] in local time, or with Z or +HH:MM");
            return -1;
        }
        if (parse_time(at->str, &due)) {
            set_error(err, size, "at must look like 2026-11-29T07:30 (local time) or 2026-11-29T07:30:00-06:00");
            return -1;
        }
    } else {
        if (!seconds || !is_number(seconds) || seconds->num != floor(seconds->num)) {
            set_error(err, size, "seconds is required and must be a whole number");
            return -1;
        }
        due = now + seconds->num;
    }
    if (due - now < MIN_SECONDS || due - now > MAX_SECONDS) {
        set_error(err, size, "a wake-up must be between 1 second and 7 days away");
        return -1;
    }
    size_t chars = 0;
    if (note && (note->type != J_STR || utf8_chars(note->str, note->len, &chars) || chars > MAX_NOTE_CHARS)) {
        set_error(err, size, "note must be text of at most 500 characters");
        return -1;
    }
    int lock = lock_state(err, size);
    if (lock < 0) return -1;
    State state;
    int rc = load_state(&state, err, size);
    if (rc == 0) {
        Entry* pending = pending_of(&state);
        if (pending) {
            snprintf(err, size, "wake-up %s is already pending for this conversation; cancel it first", pending->id);
            rc = -1;
        } else if (used_today(&state, now) >= max_per_day) {
            snprintf(err, size, "the limit of %zu wake-ups in 24 hours is reached", max_per_day);
            rc = -1;
        } else if (state.count >= MAX_ENTRIES) {
            set_error(err, size, "the wake-up schedule is full");
            rc = -1;
        }
    }
    if (rc == 0) {
        state.items = realloc(state.items, (state.count + 1) * sizeof *state.items);
        Entry* entry = &state.items[state.count++];
        memset(entry, 0, sizeof *entry);
        snprintf(entry->id, sizeof entry->id, "w%08x", arc4random());
        entry->alarm = alarm;
        snprintf(entry->conversation, sizeof entry->conversation, "%s", conversation);
        entry->created = now;
        entry->due = due;
        snprintf(entry->model, sizeof entry->model, "%s", wake_model);
        entry->note = str_dup_n(note ? note->str : "", note ? note->len : 0);
        entry->note_n = note ? note->len : 0;
        snprintf(entry->state, sizeof entry->state, "pending");
        rc = save_state(&state, err, size);
        if (rc == 0) {
            buf_puts(out, "{\"set\":");
            put_entry(out, entry, now);
            buf_printf(out, ",\"wakeups_left_today\":%zu}", max_per_day - used_today(&state, now));
        }
    }
    state_free(&state);
    close(lock);
    return rc;
}

static int op_list(Buf* out, char* err, size_t size) {
    int lock = lock_state(err, size);
    if (lock < 0) return -1;
    State state;
    int rc = load_state(&state, err, size);
    if (rc == 0) {
        const double now = now_seconds();
        buf_puts(out, "{\"pending\":[");
        Entry* pending = *conversation ? pending_of(&state) : NULL;
        if (pending) put_entry(out, pending, now);
        buf_printf(out, "],\"wakeups_left_today\":%zu}",
                   max_per_day > used_today(&state, now) ? max_per_day - used_today(&state, now) : 0);
    }
    state_free(&state);
    close(lock);
    return rc;
}

static int op_cancel(Buf* out, char* err, size_t size) {
    int lock = lock_state(err, size);
    if (lock < 0) return -1;
    State state;
    int rc = load_state(&state, err, size);
    if (rc == 0) {
        Entry* pending = *conversation ? pending_of(&state) : NULL;
        if (!pending) {
            set_error(err, size, "no wake-up is pending for this conversation");
            rc = -1;
        } else {
            snprintf(pending->state, sizeof pending->state, "cancelled");
            pending->finished = now_seconds();
            buf_printf(out, "{\"cancelled\":\"%s\"}", pending->id);
            rc = save_state(&state, err, size);
        }
    }
    state_free(&state);
    close(lock);
    return rc;
}

static void op_now(Buf* out) {
    const double now = now_seconds();
    char text[40], weekday[16];
    format_time(now, text, sizeof text);
    time_t t = (time_t)now;
    struct tm local;
    localtime_r(&t, &local);
    strftime(weekday, sizeof weekday, "%A", &local);
    buf_printf(out, "{\"now\":\"%s\",\"weekday\":\"%s\",\"epoch\":%lld}", text, weekday, (long long)now);
}

/* ---- MCP ---- */

static const char TOOLS[] =
    "{\"name\":\"timer\","
    "\"description\":\"Wakes you after a delay. set arms a timer that fires after `seconds` (1 to 604800) and "
    "gives you the `note` you wrote when it does. list shows the pending wake-up of this conversation and how many "
    "are left today. cancel removes it. Only one wake-up can be pending, and none can be armed while answering "
    "one.\","
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{"
    "\"operation\":{\"type\":\"string\",\"enum\":[\"set\",\"list\",\"cancel\"]},"
    "\"seconds\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":604800,\"description\":\"Delay, for set\"},"
    "\"note\":{\"type\":\"string\",\"default\":\"\",\"description\":\"What to remember or do when it fires, "
    "at most 500 characters\"}},"
    "\"required\":[\"operation\"],\"additionalProperties\":false},"
    "\"annotations\":{\"readOnlyHint\":false,\"destructiveHint\":false,\"idempotentHint\":false,"
    "\"openWorldHint\":false}},"
    "{\"name\":\"alarm\","
    "\"description\":\"Wakes you at a time of day. set arms an alarm for `at`, local time like "
    "2026-11-29T07:30 or with an offset like 2026-11-29T07:30:00-06:00, at most 7 days ahead. list and cancel "
    "work as for timer. now tells you the current local time, date and weekday. The same single pending wake-up "
    "serves timer and alarm.\","
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{"
    "\"operation\":{\"type\":\"string\",\"enum\":[\"set\",\"list\",\"cancel\",\"now\"]},"
    "\"at\":{\"type\":\"string\",\"description\":\"YYYY-MM-DDTHH:MM[:SS], local time, or with Z or +HH:MM\"},"
    "\"note\":{\"type\":\"string\",\"default\":\"\",\"description\":\"What to remember or do when it fires, "
    "at most 500 characters\"}},"
    "\"required\":[\"operation\"],\"additionalProperties\":false},"
    "\"annotations\":{\"readOnlyHint\":false,\"destructiveHint\":false,\"idempotentHint\":false,"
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
    const int alarm = name && name->type == J_STR && !strcmp(name->str, "alarm");
    if (!name || name->type != J_STR || (!alarm && strcmp(name->str, "timer"))) {
        reply_error(id, -32602, LIT("unknown tool"));
        return;
    }
    const JVal* arguments = json_get(params, "arguments");
    if (!arguments || arguments->type != J_OBJ) {
        tool_result(id, NULL, 0, "arguments must be an object");
        return;
    }
    const JVal *operation = NULL, *seconds = NULL, *at = NULL, *note = NULL;
    for (size_t i = 0; i < arguments->count; i++) {
        const char* key = arguments->keys[i];
        const JVal* value = arguments->items[i];
        if (!strcmp(key, "operation") && value->type == J_STR) operation = value;
        else if (!alarm && !strcmp(key, "seconds") && value->type == J_NUM) seconds = value;
        else if (alarm && !strcmp(key, "at") && value->type == J_STR) at = value;
        else if (!strcmp(key, "note") && value->type == J_STR) note = value;
        else {
            tool_result(id, NULL, 0, alarm ? "arguments must be operation, at and note"
                                           : "arguments must be operation, seconds and note");
            return;
        }
    }
    if (!operation) {
        tool_result(id, NULL, 0, "operation is required");
        return;
    }
    if (!*state_path && !(alarm && !strcmp(operation->str, "now"))) {
        tool_result(id, NULL, 0, "wake-ups are not configured for this gateway");
        return;
    }
    char err[256] = "";
    Buf out = {0};
    int rc = 0;
    if (!strcmp(operation->str, "set")) rc = op_set(alarm, seconds, at, note, &out, err, sizeof err);
    else if (!strcmp(operation->str, "list")) rc = op_list(&out, err, sizeof err);
    else if (!strcmp(operation->str, "cancel")) rc = op_cancel(&out, err, sizeof err);
    else if (alarm && !strcmp(operation->str, "now")) op_now(&out);
    else {
        rc = -1;
        set_error(err, sizeof err, alarm ? "operation must be one of: set, list, cancel, now"
                                         : "operation must be one of: set, list, cancel");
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
    json_put_string(&out, LIT("Timers and alarms that wake you in this conversation with a note you left yourself. "
                              "Check the time with alarm now before setting an alarm."));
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
            buf_puts(&out, TOOLS);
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

/* ---- setup ---- */

int main(int argc, char** argv) {
    (void)argv;
    if (argc != 1) {
        fprintf(stderr, "usage: %s (configured by MOIRAI_WAKE_* environment variables; see the source)\n", argv[0]);
        return 2;
    }
    const char* file = getenv("MOIRAI_WAKE_STATE");
    /* Without it the server still lists its tools (the gateway asks before any conversation exists) but cannot arm. */
    if (file && *file && (file[0] != '/' || strlen(file) >= PATH_MAX - 16)) {
        fprintf(stderr, "moirai timers MCP: MOIRAI_WAKE_STATE must be an absolute path\n");
        return 1;
    }
    const char* owner = getenv("MOIRAI_WAKE_CONVERSATION");
    if (owner && *owner) {
        if (!valid_conversation(owner, strlen(owner))) {
            fprintf(stderr, "moirai timers MCP: MOIRAI_WAKE_CONVERSATION must be 16 upper-case hex digits\n");
            return 1;
        }
        snprintf(conversation, sizeof conversation, "%s", owner);
    }
    const char* model = getenv("MOIRAI_WAKE_MODEL");
    if (model && *model) {
        if (!valid_model(model, strlen(model))) {
            fprintf(stderr, "moirai timers MCP: MOIRAI_WAKE_MODEL must be 1 to 128 printable ASCII characters\n");
            return 1;
        }
        snprintf(wake_model, sizeof wake_model, "%s", model);
    }
    const char* per_day = getenv("MOIRAI_WAKE_MAX_PER_DAY");
    if (per_day && *per_day) {
        char* end;
        long long value = strtoll(per_day, &end, 10);
        if (*end || value < 1 || value > CEILING_PER_DAY) {
            fprintf(stderr, "moirai timers MCP: MOIRAI_WAKE_MAX_PER_DAY must be from 1 to %d\n", CEILING_PER_DAY);
            return 1;
        }
        max_per_day = (size_t)value;
    }
    const char* turn = getenv("MOIRAI_WAKE_TURN");
    wake_turn = turn && !strcmp(turn, "1");
    if (file && *file) {
        snprintf(state_path, sizeof state_path, "%s", file);
        snprintf(lock_path, sizeof lock_path, "%s.lock", file);
        const char* slash = strrchr(file, '/');
        snprintf(state_directory, sizeof state_directory, "%.*s", slash == file ? 1 : (int)(slash - file), file);
        if (!slash[1]) {
            fprintf(stderr, "moirai timers MCP: MOIRAI_WAKE_STATE must name a file\n");
            return 1;
        }
    }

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
