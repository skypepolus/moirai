#ifndef MOIRAI_EVENTS_H
#define MOIRAI_EVENTS_H

#include <stddef.h>

/* The gateway's event stream (GET /v1/moirai/events): the last EVENTS_KEEP events, which each reader follows from
 * where it joined. moirai/wakeups.py (EventBus) is the same thing in the Python gateway; the events a tool call
 * makes are the same in both (tests/test_parity.py). A reader that falls behind loses its oldest events. */
#define EVENTS_KEEP 256
#define EVENTS_TEXT_BYTES 2000 /* the longest arguments or result text an event carries */
#define EVENTS_REASONING_INTERVAL_MS 100

typedef struct {
    unsigned long sequence;
    char type[32];
    char conversation[17];
    char* json; /* malloc'd; the whole event */
} Event;

/* Publishes an event: `fields` are JSON members, without braces ("\"call\":1,\"tool\":\"x\""), added to the type,
 * sequence number and time. `conversation` ("" for none) is what ?conversation= filters on. */
void events_publish(const char* type, const char* conversation, const char* fields);

/* The newest sequence number: a reader that joins now sees what is published after it. */
unsigned long events_newest(void);

/* A number for a tool call, to pair its call and result events. */
unsigned long events_next_call(void);

/* Waits up to `timeout_ms` for an event after `*cursor` (of `conversation` when that is not NULL); fills `out`, which
 * the caller frees with events_free, and advances the cursor. Returns 1, or 0 when nothing came. */
int events_next(unsigned long* cursor, const char* conversation, int timeout_ms, Event* out);
void events_free(Event* event);

/* `size_t n` bytes of `text`, cut to at most EVENTS_TEXT_BYTES without splitting a UTF-8 sequence; the length is returned. */
size_t events_clip(const char* text, size_t n);

/* The ISO 8601 local time of an epoch time, to the second, as python's isoformat(timespec="seconds") writes it. */
void events_local_time(double seconds, char* out, size_t size);

#endif
