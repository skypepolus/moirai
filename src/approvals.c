#include "approvals.h"

#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "events.h"

#define MAX_PENDING 64
#define MAX_ENTRIES 256
#define SUMMARY_BYTES 2000
#define DETAIL_BYTES 8000
#define TOOL_BYTES 64
#define ABANDON_SECONDS 60.0
#define KEEP_SECONDS 60.0
#define MAX_WAIT 30.0

enum { PENDING, APPROVED, DENIED, SUSPEND, WITHDRAWN, ABANDONED };
static const char* const STATE_NAME[] = {"pending", "approved", "denied", "suspend", "withdrawn", "abandoned"};

typedef struct {
    int used;
    char id[17], conversation[17], tool[TOOL_BYTES + 1], by[65];
    char *summary, *detail;
    int can_suspend, state;
    double polled, decided;
} Entry;

static Entry entries[MAX_ENTRIES];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static double abandon_seconds(void) {
    const char* value = getenv("MOIRAI_APPROVAL_ABANDON_SECONDS");    /* a test hook */
    double seconds = value && *value ? atof(value) : 0;
    return seconds > 0 ? seconds : ABANDON_SECONDS;
}

/* `text` cut to at most `limit` bytes without splitting a UTF-8 character. */
static char* clipped(const char* text, size_t n, size_t limit) {
    if (n > limit) {
        n = limit;
        while (n > 0 && ((unsigned char)text[n] & 0xC0) == 0x80) n--;
    }
    char* copy = malloc(n + 1);
    memcpy(copy, text, n);
    copy[n] = '\0';
    return copy;
}

static void entry_json(Buf* out, const Entry* e) {
    buf_puts(out, "{\"id\":");
    json_put_string(out, e->id, strlen(e->id));
    buf_puts(out, ",\"conversation\":");
    json_put_string(out, e->conversation, strlen(e->conversation));
    buf_puts(out, ",\"tool\":");
    json_put_string(out, e->tool, strlen(e->tool));
    buf_puts(out, ",\"summary\":");
    json_put_string(out, e->summary, strlen(e->summary));
    buf_puts(out, ",\"detail\":");
    json_put_string(out, e->detail, strlen(e->detail));
    buf_printf(out, ",\"can_suspend\":%s,\"state\":\"%s\",\"by\":", e->can_suspend ? "true" : "false",
               STATE_NAME[e->state]);
    json_put_string(out, e->by, strlen(e->by));
    buf_putc(out, '}');
}

/* The members of an event about `e` (events_publish adds the type, the sequence number and the time). */
static void publish(const char* type, const Entry* e) {
    Buf fields = {0}, body = {0};
    entry_json(&body, e);
    buf_put(&fields, body.p + 1, body.n - 2);    /* the entry's members, without its braces */
    buf_puts(&fields, ",\"approval\":");
    json_put_string(&fields, e->id, strlen(e->id));
    events_publish(type, e->conversation, fields.p);
    buf_free(&fields);
    buf_free(&body);
}

/* Entries are published after the lock is released: a copy of what the event shows is made under it. */
typedef struct {
    const char* type;
    Entry copy;
} Pending;

static void copy_entry(Entry* to, const Entry* from) {
    *to = *from;
    to->summary = strdup(from->summary);
    to->detail = strdup(from->detail);
}

static void free_copy(Entry* e) {
    free(e->summary);
    free(e->detail);
}

static void drop(Entry* e) {
    free(e->summary);
    free(e->detail);
    memset(e, 0, sizeof *e);
}

/* Under the lock: abandons the questions nobody polls for and forgets the old answers. Returns how many events are
 * to be published (their copies in `events`, at most MAX_ENTRIES). */
static size_t expire(Pending* events) {
    double now = now_seconds(), limit = abandon_seconds();
    size_t count = 0;
    for (int i = 0; i < MAX_ENTRIES; i++) {
        Entry* e = &entries[i];
        if (!e->used) continue;
        if (e->state == PENDING && now - e->polled > limit) {
            e->state = ABANDONED;
            e->by[0] = '\0';
            e->decided = now;
            events[count].type = "approval_decided";
            copy_entry(&events[count].copy, e);
            count++;
        }
        if (e->state != PENDING && now - e->decided > KEEP_SECONDS) drop(e);
    }
    return count;
}

static void flush(Pending* events, size_t count) {
    for (size_t i = 0; i < count; i++) {
        publish(events[i].type, &events[i].copy);
        free_copy(&events[i].copy);
    }
}

static Entry* find(const char* id) {
    char upper[17];
    size_t n = strlen(id);
    if (n != 16) return NULL;
    for (size_t i = 0; i <= n; i++) upper[i] = (char)toupper((unsigned char)id[i]);
    for (int i = 0; i < MAX_ENTRIES; i++)
        if (entries[i].used && !strcmp(entries[i].id, upper)) return &entries[i];
    return NULL;
}

static int string_field(const JVal* body, const char* key, const char** text, size_t* n, int optional) {
    const JVal* value = json_get(body, key);
    if (!value && optional) {
        *text = "";
        *n = 0;
        return 1;
    }
    if (!value || value->type != J_STR) return 0;
    *text = value->str;
    *n = value->len;
    return 1;
}

int approvals_request(const JVal* body, Buf* out, char* err, size_t errlen) {
    const char *conversation, *tool, *summary, *detail;
    size_t conversation_n, tool_n, summary_n, detail_n;
    if (!body || body->type != J_OBJ) {
        snprintf(err, errlen, "bad request: a JSON object is required");
        return 400;
    }
    if (!string_field(body, "conversation", &conversation, &conversation_n, 1) ||
        !string_field(body, "tool", &tool, &tool_n, 1) || !string_field(body, "summary", &summary, &summary_n, 1) ||
        !string_field(body, "detail", &detail, &detail_n, 1)) {
        snprintf(err, errlen, "conversation, tool, summary and detail must be strings");
        return 400;
    }
    int hex = conversation_n == 16;
    for (size_t i = 0; hex && i < conversation_n; i++) hex = isxdigit((unsigned char)conversation[i]) != 0;
    int blank = 1;
    for (size_t i = 0; i < summary_n; i++) blank &= isspace((unsigned char)summary[i]) != 0;
    if (!hex || !tool_n || tool_n > TOOL_BYTES || blank) {
        snprintf(err, errlen, "an approval needs a 16-digit conversation, a tool of at most %d bytes and a summary",
                 TOOL_BYTES);
        return 400;
    }
    const JVal* can = json_get(body, "can_suspend");
    Pending* events = calloc(MAX_ENTRIES, sizeof *events);
    pthread_mutex_lock(&lock);
    size_t count = expire(events);
    int pending = 0, slot = -1;
    for (int i = 0; i < MAX_ENTRIES; i++) {
        if (entries[i].used && entries[i].state == PENDING) pending++;
        if (!entries[i].used && slot < 0) slot = i;
    }
    if (pending >= MAX_PENDING || slot < 0) {
        pthread_mutex_unlock(&lock);
        flush(events, count);
        free(events);
        snprintf(err, errlen, "too many approvals are waiting");
        return 429;
    }
    Entry* e = &entries[slot];
    memset(e, 0, sizeof *e);
    e->used = 1;
    unsigned long long random_id;
    FILE* source = fopen("/dev/urandom", "rb");
    if (!source || fread(&random_id, sizeof random_id, 1, source) != 1) random_id = (unsigned long long)now_seconds();
    if (source) fclose(source);
    snprintf(e->id, sizeof e->id, "%016llX", random_id);
    for (size_t i = 0; i < 16; i++) e->conversation[i] = (char)toupper((unsigned char)conversation[i]);
    memcpy(e->tool, tool, tool_n);
    e->summary = clipped(summary, summary_n, SUMMARY_BYTES);
    e->detail = clipped(detail, detail_n, DETAIL_BYTES);
    e->can_suspend = can && can->type == J_BOOL && can->boolean;
    e->state = PENDING;
    e->polled = now_seconds();
    entry_json(out, e);
    Entry copy;
    copy_entry(&copy, e);
    pthread_mutex_unlock(&lock);
    flush(events, count);
    free(events);
    publish("approval_request", &copy);
    free_copy(&copy);
    return 0;
}

void approvals_list(Buf* out) {
    Pending* events = calloc(MAX_ENTRIES, sizeof *events);
    pthread_mutex_lock(&lock);
    size_t count = expire(events);
    buf_puts(out, "{\"approvals\":[");
    int first = 1;
    for (int i = 0; i < MAX_ENTRIES; i++) {
        if (!entries[i].used || entries[i].state != PENDING) continue;
        if (!first) buf_putc(out, ',');
        first = 0;
        entry_json(out, &entries[i]);
    }
    buf_puts(out, "]}");
    pthread_mutex_unlock(&lock);
    flush(events, count);
    free(events);
}

int approvals_get(const char* id, double wait, Buf* out, char* err, size_t errlen) {
    if (wait < 0) wait = 0;
    if (wait > MAX_WAIT) wait = MAX_WAIT;
    double deadline = now_seconds() + wait;
    Pending* events = calloc(MAX_ENTRIES, sizeof *events);
    size_t count = 0;
    int rc = 0;
    pthread_mutex_lock(&lock);
    for (;;) {
        count += expire(events + count);
        Entry* e = find(id);
        if (!e) {
            snprintf(err, errlen, "no such approval (it was answered long ago, or abandoned)");
            rc = 404;
            break;
        }
        if (e->state == PENDING) e->polled = now_seconds();
        double remaining = deadline - now_seconds();
        if (e->state != PENDING || remaining <= 0) {
            entry_json(out, e);
            break;
        }
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        double slice = remaining < 1.0 ? remaining : 1.0;
        until.tv_sec += (time_t)slice;
        until.tv_nsec += (long)((slice - (double)(time_t)slice) * 1e9);
        if (until.tv_nsec >= 1000000000L) {
            until.tv_sec++;
            until.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&changed, &lock, &until);
    }
    pthread_mutex_unlock(&lock);
    flush(events, count);
    free(events);
    return rc;
}

int approvals_decide(const char* id, const char* decision, const char* by, Buf* out, char* err, size_t errlen) {
    int state;
    if (decision && !strcmp(decision, "approve")) state = APPROVED;
    else if (decision && !strcmp(decision, "deny")) state = DENIED;
    else if (decision && !strcmp(decision, "suspend")) state = SUSPEND;
    else if (decision && !strcmp(decision, "withdraw")) state = WITHDRAWN;
    else {
        snprintf(err, errlen, "decision must be approve, deny, suspend or withdraw");
        return 400;
    }
    Pending* events = calloc(MAX_ENTRIES, sizeof *events);
    pthread_mutex_lock(&lock);
    size_t count = expire(events);
    Entry* e = find(id);
    int rc = 0;
    Entry copy;
    int publish_it = 0;
    if (!e) {
        snprintf(err, errlen, "no such approval (it was answered long ago, or abandoned)");
        rc = 404;
    } else if (e->state != PENDING) {
        snprintf(err, errlen, "already %s", STATE_NAME[e->state]);
        entry_json(out, e);
        rc = 409;
    } else if (state == SUSPEND && !e->can_suspend) {
        snprintf(err, errlen, "this call cannot be approved with the model suspended");
        rc = 400;
    } else {
        e->state = state;
        e->decided = now_seconds();
        size_t n = by ? strlen(by) : 0;
        if (n > 64) {
            n = 64;
            while (n > 0 && ((unsigned char)by[n] & 0xC0) == 0x80) n--;
        }
        memcpy(e->by, by ? by : "", n);
        e->by[n] = '\0';
        entry_json(out, e);
        copy_entry(&copy, e);
        publish_it = 1;
        pthread_cond_broadcast(&changed);
    }
    pthread_mutex_unlock(&lock);
    flush(events, count);
    free(events);
    if (publish_it) {
        publish("approval_decided", &copy);
        free_copy(&copy);
    }
    return rc;
}
