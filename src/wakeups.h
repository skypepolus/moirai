#ifndef MOIRAI_WAKEUPS_H
#define MOIRAI_WAKEUPS_H

#include <signal.h>
#include <stddef.h>

#include "buf.h"
#include "json.h"
#include "mcp.h"

/*
 * Wake-ups in the C gateway: what moirai/wakeups.py is in the Python one, with the same schedule file, limits,
 * messages and events (tests/test_wakeups.py runs the same scenarios against both).
 *
 * The model arms a wake-up with the `timer` and `alarm` tools of moirai-timers, which only keeps the schedule file.
 * The gateway's event loop reads that file; when a wake-up is due it asks the gateway (through WakeDeliver) to run a
 * turn of the wake-up's conversation whose message is the note, and publishes what the model answered on
 * GET /v1/moirai/events. A wake-up is delivered at most once: it is marked fired when its turn starts.
 */

typedef struct {
    char id[64];
    int alarm; /* 1 for an alarm, 0 for a timer */
    char conversation[17];
    double created, due, finished;
    char* note;
    char model[129]; /* "" when the entry names none */
    char state[12];  /* pending, fired, cancelled or dropped */
} WakeEntry;

typedef struct {
    char* server;        /* the MCP server that holds the schedule */
    int max_per_day;     /* wake-ups delivered in 24 hours, 1 to 1,000 */
    double poll_seconds; /* 0.05 to 60 */
    double grace_seconds;/* how long one that cannot be delivered is retried before it is dropped, 10 to 86,400 */
    double retry_seconds;/* 0.05 to 3,600 */
    char* state_file;    /* absolute path of the schedule */
} WakeConfig;

/* Validates the "wakeups" section (python: wakeups.validate_config): only the keys above, `server` naming a configured
 * MCP server, and at least one model that can arm a wake-up (`orchestrating` > 0). Returns 0, or -1 with err set. */
int wake_config_parse(const JVal* section, const McpRegistry* servers, size_t orchestrating, WakeConfig* out,
                      char* err, size_t errlen);
void wake_config_free(WakeConfig* config);

/* ---- the schedule file ---- */

/* Appends the pending entries due at `now`, oldest first, to *out (free with wake_entries_free). 0 or -1. */
int wake_schedule_due(const char* path, double now, WakeEntry** out, size_t* count, char* err, size_t errlen);
/* How many wake-ups were delivered in the 24 hours before `now`. */
int wake_schedule_fired_recently(const char* path, double now, size_t* count, char* err, size_t errlen);
/* Marks a pending entry `state` ("fired" or "dropped"): 1 when it was, 0 when it is no longer pending (cancelled
 * meanwhile), -1 on an error. */
int wake_schedule_finish(const char* path, const char* id, const char* state, double now, char* err, size_t errlen);
void wake_entries_free(WakeEntry* entries, size_t count);

/* The message a fired wake-up adds to its conversation. */
void wake_message(const WakeEntry* entry, double now, Buf* out);

/* ---- the scheduler ---- */

typedef struct WakeScheduler WakeScheduler;

/* What a delivery attempt did. `started` is set (by wake_started) once the turn is certain to run, which is when the
 * wake-up counts as delivered; `reply` and `finish` are the model's answer. */
typedef struct {
    WakeScheduler* scheduler;
    const WakeEntry* entry;
    int started;
    Buf reply;
    char finish[32];
    char reason[512];
} WakeOutcome;

#define WAKE_DELIVERED 0
#define WAKE_DEFERRED 1 /* the gateway cannot take it now: try again after retry_seconds, until the grace time */
#define WAKE_FAILED (-1)

/* Runs the turn; returns WAKE_DELIVERED, or WAKE_DEFERRED/WAKE_FAILED with outcome->reason. */
typedef int (*WakeDeliver)(void* context, const WakeEntry* entry, const char* message, WakeOutcome* outcome);

/* Called by a delivery when its turn is certain to run: marks the entry fired. Returns 0 when it no longer was pending. */
int wake_started(WakeOutcome* outcome);

/* Creates a scheduler for the gateway's event loop. `config` is copied. */
WakeScheduler* wake_scheduler_start(const WakeConfig* config, WakeDeliver deliver, void* context,
                                    volatile sig_atomic_t* stop);
/* One pass over what is due, as the event loop does every poll_seconds (for tests of the logic). */
void wake_scheduler_tick(WakeScheduler* scheduler, double now);
/* Runs a tick when the configured poll interval has elapsed. */
void wake_scheduler_poll(WakeScheduler* scheduler, double now);
void wake_scheduler_free(WakeScheduler* scheduler);

#endif
