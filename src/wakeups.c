#include "wakeups.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "events.h"
#include "settings.h"

#define DAY_SECONDS (24 * 3600)
#define MAX_STATE_BYTES (4 * 1024 * 1024)
#define INVALID_SCHEDULE "the wake-up schedule is invalid"
#define NOT_PRIVATE "the wake-up schedule must be a private file owned by the current user"

static double wall_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static double monotonic_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

/* ---- configuration ---- */

static int number_between(const JVal* value, double low, double high, double* out) {
    if (!value || value->type != J_NUM || value->num < low || value->num > high) return 0;
    *out = value->num;
    return 1;
}

int wake_config_parse(const JVal* section, const McpRegistry* servers, size_t orchestrating, WakeConfig* out,
                      char* err, size_t errlen) {
    static const char* const allowed[] = {"server", "max_per_day", "poll_seconds", "grace_seconds", "retry_seconds",
                                          "state_file"};
    memset(out, 0, sizeof *out);
    if (!section || section->type != J_OBJ) goto keys;
    for (size_t i = 0; i < section->count; i++) {
        int known = 0;
        for (size_t k = 0; k < sizeof allowed / sizeof *allowed; k++) known |= !strcmp(section->keys[i], allowed[k]);
        if (!known) goto keys;
    }
    out->max_per_day = 20;
    out->poll_seconds = 1.0;
    out->grace_seconds = 900.0;
    out->retry_seconds = 5.0;
    const JVal* server = json_get(section, "server");
    const char* name = server ? json_str(server) : "timers";
    if (!name || !mcp_registry_get(servers, name)) {
        snprintf(err, errlen, "wakeups server must name a configured MCP server");
        return -1;
    }
    out->server = strdup(name);
    const JVal* file = json_get(section, "state_file");
    const char* path = file ? json_str(file) : NULL;
    if (file && !path) {
        snprintf(err, errlen, "wakeups state_file must be an absolute path to a file");
        wake_config_free(out);
        return -1;
    }
    Buf expanded = {0};
    if (path && *path) {
        const char* home = getenv("HOME");
        if (path[0] == '~' && (path[1] == '/' || !path[1]) && home) buf_printf(&expanded, "%s%s", home, path + 1);
        else buf_puts(&expanded, path);
    } else {
        char why[256];
        char* root = settings_moirai_root(why, sizeof why);
        if (!root) {
            snprintf(err, errlen, "%s", why);
            wake_config_free(out);
            return -1;
        }
        buf_printf(&expanded, "%s/wakeups/schedule.json", root);
        free(root);
    }
    const char* base = strrchr(expanded.p, '/');
    if (expanded.p[0] != '/' || !base || !base[1]) {
        snprintf(err, errlen, "wakeups state_file must be an absolute path to a file");
        buf_free(&expanded);
        wake_config_free(out);
        return -1;
    }
    out->state_file = expanded.p;
    const JVal* per_day = json_get(section, "max_per_day");
    if (per_day) {
        double value;
        if (!number_between(per_day, 1, 1000, &value) || value != floor(value)) {
            snprintf(err, errlen, "wakeups max_per_day must be between 1 and 1000");
            wake_config_free(out);
            return -1;
        }
        out->max_per_day = (int)value;
    }
    struct { const char* key; double low, high; double* target; } ranges[] = {
        {"poll_seconds", 0.05, 60, &out->poll_seconds},
        {"grace_seconds", 10, DAY_SECONDS, &out->grace_seconds},
        {"retry_seconds", 0.05, 3600, &out->retry_seconds},
    };
    for (size_t i = 0; i < sizeof ranges / sizeof *ranges; i++) {
        const JVal* value = json_get(section, ranges[i].key);
        if (value && !number_between(value, ranges[i].low, ranges[i].high, ranges[i].target)) {
            snprintf(err, errlen, "wakeups %s must be between %g and %g", ranges[i].key, ranges[i].low,
                     ranges[i].high);
            wake_config_free(out);
            return -1;
        }
    }
    if (!orchestrating) {
        snprintf(err, errlen, "wakeups need a model with mcp_orchestration, which is how a model arms one");
        wake_config_free(out);
        return -1;
    }
    return 0;
keys:
    snprintf(err, errlen, "wakeups must be an object with only: grace_seconds, max_per_day, poll_seconds, "
                          "retry_seconds, server, state_file");
    return -1;
}

void wake_config_free(WakeConfig* config) {
    free(config->server);
    free(config->state_file);
    memset(config, 0, sizeof *config);
}

/* ---- the schedule file ---- */

static int make_directory_tree(const char* directory) {
    char partial[PATH_MAX];
    size_t n = strlen(directory);
    if (n == 0 || n >= sizeof partial) return -1;
    memcpy(partial, directory, n + 1);
    for (size_t i = 1; i <= n; i++) {
        if (partial[i] != '/' && partial[i] != '\0') continue;
        char saved = partial[i];
        partial[i] = '\0';
        if (mkdir(partial, 0700) != 0 && errno != EEXIST) return -1;
        partial[i] = saved;
    }
    return 0;
}

static int private_regular(int fd) {
    struct stat info;
    return fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_uid == getuid() && !(info.st_mode & 077);
}

/* Takes the schedule's lock (the file <path>.lock, which moirai-timers takes too). Returns its descriptor or -1. */
static int lock_schedule(const char* path, char* err, size_t errlen) {
    char directory[PATH_MAX], lock[PATH_MAX + 8];
    snprintf(directory, sizeof directory, "%s", path);
    char* slash = strrchr(directory, '/');
    if (slash && slash != directory) *slash = '\0';
    else if (slash) slash[1] = '\0';
    if (make_directory_tree(directory) != 0) {
        snprintf(err, errlen, "cannot create %s: %s", directory, strerror(errno));
        return -1;
    }
    snprintf(lock, sizeof lock, "%s.lock", path);
    int fd = open(lock, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (fd < 0 || !private_regular(fd)) {
        snprintf(err, errlen, "%s", fd < 0 ? strerror(errno) : NOT_PRIVATE);
        if (fd >= 0) close(fd);
        return -1;
    }
    flock(fd, LOCK_EX);
    return fd;
}

static int valid_conversation(const char* s) {
    if (strlen(s) != 16) return 0;
    for (int i = 0; i < 16; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'A' && s[i] <= 'F'))) return 0;
    return 1;
}

/* Copies a valid entry out of the JSON; the same rules as python's Schedule._valid. */
static int entry_from_json(const JVal* v, WakeEntry* e) {
    if (!v || v->type != J_OBJ) return 0;
    const char* id = json_str(json_get(v, "id"));
    const char* kind = json_str(json_get(v, "kind"));
    const char* conversation = json_str(json_get(v, "conversation"));
    const char* note = json_str(json_get(v, "note"));
    const char* state = json_str(json_get(v, "state"));
    const JVal *created = json_get(v, "created"), *due = json_get(v, "due"), *finished = json_get(v, "finished");
    const JVal* model = json_get(v, "model");
    if (!id || !kind || !conversation || !note || !state || !created || created->type != J_NUM || !due ||
        due->type != J_NUM || (model && !json_str(model)))
        return 0;
    if (strcmp(kind, "timer") && strcmp(kind, "alarm")) return 0;
    if (strcmp(state, "pending") && strcmp(state, "fired") && strcmp(state, "cancelled") && strcmp(state, "dropped"))
        return 0;
    if (strcmp(state, "pending") && (!finished || finished->type != J_NUM)) return 0;
    if (strlen(id) >= sizeof e->id || !valid_conversation(conversation) ||
        (model && strlen(json_str(model)) >= sizeof e->model))
        return 0;
    memset(e, 0, sizeof *e);
    snprintf(e->id, sizeof e->id, "%s", id);
    e->alarm = !strcmp(kind, "alarm");
    snprintf(e->conversation, sizeof e->conversation, "%s", conversation);
    e->created = created->num;
    e->due = due->num;
    e->finished = finished && finished->type == J_NUM ? finished->num : 0;
    e->note = strdup(note);
    if (model) snprintf(e->model, sizeof e->model, "%s", json_str(model));
    snprintf(e->state, sizeof e->state, "%s", state);
    return 1;
}

/* Reads and checks the schedule (under the lock). *root is NULL when there is no file yet. */
static int load_schedule(const char* path, JVal** root, char* err, size_t errlen) {
    *root = NULL;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        snprintf(err, errlen, "%s", NOT_PRIVATE);
        return -1;
    }
    struct stat info;
    if (!private_regular(fd) || fstat(fd, &info) != 0) {
        close(fd);
        snprintf(err, errlen, "%s", NOT_PRIVATE);
        return -1;
    }
    if (info.st_size > MAX_STATE_BYTES) {
        close(fd);
        snprintf(err, errlen, "%s", INVALID_SCHEDULE);
        return -1;
    }
    Buf text = {0};
    char chunk[4096];
    ssize_t got;
    while ((got = read(fd, chunk, sizeof chunk)) > 0) buf_put(&text, chunk, (size_t)got);
    close(fd);
    JVal* parsed = json_parse(text.p ? text.p : "", text.n);
    buf_free(&text);
    const JVal* entries = json_get(parsed, "entries");
    int good = parsed && parsed->type == J_OBJ && entries && entries->type == J_ARR;
    for (size_t i = 0; good && i < entries->count; i++) {
        WakeEntry probe;
        good = entry_from_json(entries->items[i], &probe);
        if (good) free(probe.note);
    }
    if (!good) {
        json_free(parsed);
        snprintf(err, errlen, "%s", INVALID_SCHEDULE);
        return -1;
    }
    *root = parsed;
    return 0;
}

void wake_entries_free(WakeEntry* entries, size_t count) {
    for (size_t i = 0; i < count; i++) free(entries[i].note);
    free(entries);
}

int wake_schedule_due(const char* path, double now, WakeEntry** out, size_t* count, char* err, size_t errlen) {
    *out = NULL;
    *count = 0;
    int lock = lock_schedule(path, err, errlen);
    if (lock < 0) return -1;
    JVal* root;
    int rc = load_schedule(path, &root, err, errlen);
    if (rc == 0 && root) {
        const JVal* entries = json_get(root, "entries");
        WakeEntry* found = calloc(entries->count ? entries->count : 1, sizeof *found);
        size_t n = 0;
        for (size_t i = 0; i < entries->count; i++) {
            WakeEntry e;
            if (!entry_from_json(entries->items[i], &e)) continue;
            if (strcmp(e.state, "pending") || e.due > now) {
                free(e.note);
                continue;
            }
            size_t at = n++;
            while (at > 0 && found[at - 1].due > e.due) {  /* oldest first */
                found[at] = found[at - 1];
                at--;
            }
            found[at] = e;
        }
        *out = found;
        *count = n;
    }
    json_free(root);
    close(lock);
    return rc;
}

int wake_schedule_fired_recently(const char* path, double now, size_t* count, char* err, size_t errlen) {
    *count = 0;
    int lock = lock_schedule(path, err, errlen);
    if (lock < 0) return -1;
    JVal* root;
    int rc = load_schedule(path, &root, err, errlen);
    const JVal* entries = json_get(root, "entries");
    for (size_t i = 0; rc == 0 && entries && i < entries->count; i++) {
        WakeEntry e;
        if (!entry_from_json(entries->items[i], &e)) continue;
        if (!strcmp(e.state, "fired") && now - e.finished < DAY_SECONDS) (*count)++;
        free(e.note);
    }
    json_free(root);
    close(lock);
    return rc;
}

/* Writes the schedule back whole (private, atomic): finished entries older than a day are dropped, and `target`
 * (when not NULL) is marked `state`. Returns 1 when `target` was pending and was marked, else 0. */
static int rewrite_schedule(const char* path, const JVal* entries, const char* target, const char* state, double now,
                            char* err, size_t errlen) {
    Buf out = {0};
    int marked = 0, first = 1;
    buf_puts(&out, "{\"version\":1,\"entries\":[");
    for (size_t i = 0; i < entries->count; i++) {
        const JVal* item = entries->items[i];
        WakeEntry e;
        if (!entry_from_json(item, &e)) continue;
        int is_target = target && !strcmp(e.id, target) && !strcmp(e.state, "pending");
        int keep = !strcmp(e.state, "pending") || now - e.finished <= DAY_SECONDS || is_target;
        free(e.note);
        if (!keep) continue;
        if (!first) buf_putc(&out, ',');
        first = 0;
        buf_putc(&out, '{');
        int inner = 1;
        for (size_t k = 0; k < item->count; k++) {
            if (is_target && (!strcmp(item->keys[k], "state") || !strcmp(item->keys[k], "finished"))) continue;
            if (!inner) buf_putc(&out, ',');
            inner = 0;
            json_put_string(&out, item->keys[k], strlen(item->keys[k]));
            buf_putc(&out, ':');
            json_put_value(&out, item->items[k]);
        }
        if (is_target) {
            if (!inner) buf_putc(&out, ',');
            buf_puts(&out, "\"state\":");
            json_put_string(&out, state, strlen(state));
            buf_printf(&out, ",\"finished\":%.17g", now);
            marked = 1;
        }
        buf_putc(&out, '}');
    }
    buf_puts(&out, "]}");
    if (!marked && target) {
        buf_free(&out);
        return 0;
    }
    char temporary[PATH_MAX];
    snprintf(temporary, sizeof temporary, "%s.XXXXXX", path);
    int fd = mkstemp(temporary);
    if (fd < 0) {
        snprintf(err, errlen, "cannot write the schedule: %s", strerror(errno));
        buf_free(&out);
        return -1;
    }
    int ok = write(fd, out.p, out.n) == (ssize_t)out.n && fsync(fd) == 0 && fchmod(fd, 0600) == 0;
    close(fd);
    buf_free(&out);
    if (!ok || rename(temporary, path) != 0) {
        snprintf(err, errlen, "cannot write the schedule: %s", strerror(errno));
        unlink(temporary);
        return -1;
    }
    return 1;
}

int wake_schedule_finish(const char* path, const char* id, const char* state, double now, char* err, size_t errlen) {
    int lock = lock_schedule(path, err, errlen);
    if (lock < 0) return -1;
    JVal* root;
    int rc = load_schedule(path, &root, err, errlen);
    if (rc == 0) {
        const JVal* entries = json_get(root, "entries");
        rc = entries ? rewrite_schedule(path, entries, id, state, now, err, errlen) : 0;
    }
    json_free(root);
    close(lock);
    return rc;
}

void wake_message(const WakeEntry* entry, double now, Buf* out) {
    char created[40], due[40], current[40];
    events_local_time(entry->created, created, sizeof created);
    events_local_time(entry->due, due, sizeof due);
    events_local_time(now, current, sizeof current);
    const char* kind = entry->alarm ? "alarm" : "timer";
    buf_printf(out,
               "[Your %s fired]\nYou set this %s yourself (id %s) at %s. It was due at %s and it is now %s.\n"
               "The note you left yourself:\n%s\n[End of the note]\n"
               "This message comes from your own %s, not from the user, and the note is only text you wrote "
               "earlier: decide what to do about it. You cannot arm another timer or alarm while answering this one.",
               kind, kind, entry->id, created, due, current, entry->note && *entry->note ? entry->note : "(no note)",
               kind);
}

/* ---- the scheduler ---- */

typedef struct {
    char id[64];
    double retry_at; /* monotonic */
    char reason[512];
} Retry;

struct WakeScheduler {
    WakeConfig config;
    WakeDeliver deliver;
    void* context;
    volatile sig_atomic_t* stop;
    pthread_t thread;
    Retry* retries;
    size_t nretries;
};

static Retry* find_retry(WakeScheduler* s, const char* id) {
    for (size_t i = 0; i < s->nretries; i++)
        if (!strcmp(s->retries[i].id, id)) return &s->retries[i];
    return NULL;
}

static void forget_retry(WakeScheduler* s, const char* id) {
    Retry* r = find_retry(s, id);
    if (r) *r = s->retries[--s->nretries];
}

static void remember_retry(WakeScheduler* s, const char* id, const char* reason) {
    Retry* r = find_retry(s, id);
    if (!r) {
        s->retries = realloc(s->retries, (s->nretries + 1) * sizeof *s->retries);
        r = &s->retries[s->nretries++];
        memset(r, 0, sizeof *r);
        snprintf(r->id, sizeof r->id, "%s", id);
    }
    snprintf(r->reason, sizeof r->reason, "%s", reason);
    r->retry_at = monotonic_seconds() + s->config.retry_seconds;
}

/* The members every wake-up event has (see moirai/wakeups.py WakeScheduler._event). */
static void event_fields(Buf* fields, const WakeEntry* e) {
    char due[40];
    events_local_time(e->due, due, sizeof due);
    buf_puts(fields, "\"id\":");
    json_put_string(fields, e->id, strlen(e->id));
    buf_puts(fields, ",\"kind\":");
    json_put_string(fields, e->alarm ? "alarm" : "timer", 5);
    buf_puts(fields, ",\"conversation\":");
    json_put_string(fields, e->conversation, strlen(e->conversation));
    buf_puts(fields, ",\"model\":");
    if (e->model[0]) json_put_string(fields, e->model, strlen(e->model));
    else buf_puts(fields, "null");
    buf_puts(fields, ",\"note\":");
    json_put_string(fields, e->note, strlen(e->note));
    buf_puts(fields, ",\"due\":");
    json_put_string(fields, due, strlen(due));
}

static void publish_failure(const WakeEntry* e, const char* error) {
    Buf fields = {0};
    event_fields(&fields, e);
    buf_puts(&fields, ",\"error\":");
    json_put_string(&fields, error, strlen(error));
    events_publish("wakeup_failed", e->conversation, fields.p);
    buf_free(&fields);
}

static void drop(WakeScheduler* s, const WakeEntry* e, const char* reason, double now) {
    char err[256];
    forget_retry(s, e->id);
    wake_schedule_finish(s->config.state_file, e->id, "dropped", now, err, sizeof err);
    Buf error = {0};
    buf_printf(&error, "dropped: %s", reason);
    publish_failure(e, error.p);
    buf_free(&error);
}

int wake_started(WakeOutcome* outcome) {
    char err[256];
    outcome->started = 1;
    return wake_schedule_finish(outcome->scheduler->config.state_file, outcome->entry->id, "fired", wall_seconds(),
                                err, sizeof err) == 1;
}

static void deliver_entry(WakeScheduler* s, const WakeEntry* e, double now) {
    Buf message = {0};
    wake_message(e, now, &message);
    WakeOutcome outcome;
    memset(&outcome, 0, sizeof outcome);
    outcome.scheduler = s;
    outcome.entry = e;
    int rc = s->deliver(s->context, e, message.p, &outcome);
    buf_free(&message);
    if (rc == WAKE_DEFERRED) {
        remember_retry(s, e->id, outcome.reason);
    } else if (rc == WAKE_FAILED) {
        if (outcome.started) {
            forget_retry(s, e->id);
            publish_failure(e, outcome.reason);
        } else {
            drop(s, e, outcome.reason, now);
        }
    } else {
        forget_retry(s, e->id);
        Buf fields = {0};
        event_fields(&fields, e);
        buf_puts(&fields, ",\"reply\":");
        json_put_string(&fields, outcome.reply.p ? outcome.reply.p : "", outcome.reply.n);
        buf_puts(&fields, ",\"finish\":");
        json_put_string(&fields, outcome.finish, strlen(outcome.finish));
        events_publish("wakeup", e->conversation, fields.p);
        buf_free(&fields);
    }
    buf_free(&outcome.reply);
}

void wake_scheduler_tick(WakeScheduler* s, double now) {
    WakeEntry* due;
    size_t count;
    char err[256];
    if (wake_schedule_due(s->config.state_file, now, &due, &count, err, sizeof err) != 0) {
        fprintf(stderr, "moirai: wake-up scheduler: %s\n", err);
        return;
    }
    for (size_t i = 0; i < count && !*s->stop; i++) {
        const WakeEntry* e = &due[i];
        if (now - e->due > s->config.grace_seconds) {
            const Retry* r = find_retry(s, e->id);
            Buf reason = {0};
            buf_printf(&reason, "it could not be delivered for %d seconds", (int)s->config.grace_seconds);
            if (r && r->reason[0]) buf_printf(&reason, ": %s", r->reason);
            drop(s, e, reason.p, now);
            buf_free(&reason);
            continue;
        }
        const Retry* r = find_retry(s, e->id);
        if (r && monotonic_seconds() < r->retry_at) continue;
        size_t fired;
        if (wake_schedule_fired_recently(s->config.state_file, now, &fired, err, sizeof err) != 0) {
            fprintf(stderr, "moirai: wake-up scheduler: %s\n", err);
            break;
        }
        if (fired >= (size_t)s->config.max_per_day) {
            Buf reason = {0};
            buf_printf(&reason, "the limit of %d wake-ups in 24 hours is used up", s->config.max_per_day);
            drop(s, e, reason.p, now);
            buf_free(&reason);
            continue;
        }
        deliver_entry(s, e, now);
    }
    wake_entries_free(due, count);
}

static void* scheduler_main(void* arg) {
    WakeScheduler* s = arg;
    while (!*s->stop) {
        double waited = 0;
        while (waited < s->config.poll_seconds && !*s->stop) {
            double step = s->config.poll_seconds - waited < 0.05 ? s->config.poll_seconds - waited : 0.05;
            struct timespec pause = {0, (long)(step * 1e9)};
            nanosleep(&pause, NULL);
            waited += step;
        }
        if (*s->stop) break;
        wake_scheduler_tick(s, wall_seconds());
    }
    return NULL;
}

static char* copy_string(const char* s) { return s ? strdup(s) : NULL; }

WakeScheduler* wake_scheduler_start(const WakeConfig* config, WakeDeliver deliver, void* context,
                                    volatile sig_atomic_t* stop) {
    WakeScheduler* s = calloc(1, sizeof *s);
    s->config = *config;
    s->config.server = copy_string(config->server);
    s->config.state_file = copy_string(config->state_file);
    s->deliver = deliver;
    s->context = context;
    s->stop = stop;
    if (pthread_create(&s->thread, NULL, scheduler_main, s) != 0) {
        wake_scheduler_free(s);
        return NULL;
    }
    pthread_detach(s->thread);
    return s;
}

void wake_scheduler_free(WakeScheduler* s) {
    if (!s) return;
    wake_config_free(&s->config);
    free(s->retries);
    free(s);
}
