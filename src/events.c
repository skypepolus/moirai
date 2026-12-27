#include "events.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "buf.h"
#include "ipc.h"
#include "json.h"

static Event local_ring[EVENTS_KEEP];
static unsigned long local_sequence, local_calls;

static void event_sleep(int milliseconds) {
    struct timespec delay = {0, (long)milliseconds * 1000000L};
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
}

void events_local_time(double seconds, char* out, size_t size) {
    time_t whole = (time_t)floor(seconds);
    struct tm parts;
    char zone[8];
    localtime_r(&whole, &parts);
    strftime(out, size, "%Y-%m-%dT%H:%M:%S", &parts);
    strftime(zone, sizeof zone, "%z", &parts); /* +hhmm; ISO 8601 wants +hh:mm */
    size_t n = strlen(out);
    if (strlen(zone) == 5 && n + 7 <= size) snprintf(out + n, size - n, "%.3s:%.2s", zone, zone + 3);
}

static void local_time(char* out, size_t size) {
    events_local_time((double)time(NULL), out, size);
}

void events_publish(const char* type, const char* conversation, const char* fields) {
    char when[40];
    local_time(when, sizeof when);
    Buf json = {0};
    buf_puts(&json, "{\"type\":");
    json_put_str(&json, type);
    GatewayIpc* state = ipc_gateway();
    if (!state) {
        unsigned long number = ++local_sequence;
        buf_printf(&json, ",\"sequence\":%lu,\"time\":", number);
        json_put_str(&json, when);
        if (fields && *fields) {
            buf_putc(&json, ',');
            buf_puts(&json, fields);
        }
        buf_putc(&json, '}');
        Event* slot = &local_ring[number % EVENTS_KEEP];
        free(slot->json);
        slot->sequence = number;
        snprintf(slot->type, sizeof slot->type, "%s", type);
        snprintf(slot->conversation, sizeof slot->conversation, "%s", conversation ? conversation : "");
        slot->json = json.p;
        return;
    }
    if (ipc_lock()) {
        buf_free(&json);
        return;
    }
    unsigned long number = ++state->event_sequence;
    buf_printf(&json, ",\"sequence\":%lu,\"time\":", number);
    json_put_str(&json, when);
    if (fields && *fields) {
        buf_putc(&json, ',');
        buf_puts(&json, fields);
    }
    buf_putc(&json, '}');
    IpcEvent* slot = &state->events[number % EVENTS_KEEP];
    slot->sequence = number;
    snprintf(slot->type, sizeof slot->type, "%s", type);
    snprintf(slot->conversation, sizeof slot->conversation, "%s", conversation ? conversation : "");
    if (json.n >= sizeof slot->json) {
        fprintf(stderr, "moirai: event %s is too large for shared memory (%zu bytes)\n",
                type, json.n);
        slot->json_n = 0;
    } else {
        slot->json_n = (uint32_t)json.n;
        memcpy(slot->json, json.p, slot->json_n);
    }
    if (slot->json_n < sizeof slot->json) slot->json[slot->json_n] = 0;
    ipc_unlock();
    buf_free(&json);
}

unsigned long events_newest(void) {
    GatewayIpc* state = ipc_gateway();
    if (!state) return local_sequence;
    if (ipc_lock()) return 0;
    unsigned long newest = state->event_sequence;
    ipc_unlock();
    return newest;
}

unsigned long events_next_call(void) {
    GatewayIpc* state = ipc_gateway();
    if (!state) return ++local_calls;
    if (ipc_lock()) return 0;
    unsigned long call = ++state->next_call;
    ipc_unlock();
    return call;
}

int events_next(unsigned long* cursor, const char* conversation, int timeout_ms, Event* out) {
    struct timespec now, deadline;
    clock_gettime(CLOCK_MONOTONIC, &now);
    long started = now.tv_sec * 1000L + now.tv_nsec / 1000000L;
    long ends = started + timeout_ms;
    GatewayIpc* state = ipc_gateway();
    for (long remaining = timeout_ms;;) {
        if (state) {
            if (!ipc_lock()) {
                unsigned long sequence = state->event_sequence;
                if (sequence > EVENTS_KEEP && *cursor < sequence - EVENTS_KEEP) *cursor = sequence - EVENTS_KEEP;
                while (*cursor < sequence) {
                    const IpcEvent* candidate = &state->events[++*cursor % EVENTS_KEEP];
                    if (conversation && strcmp(candidate->conversation, conversation)) continue;
                    out->sequence = candidate->sequence;
                    memcpy(out->type, candidate->type, sizeof out->type);
                    memcpy(out->conversation, candidate->conversation, sizeof out->conversation);
                    out->json = candidate->json_n ? str_dup_n(candidate->json, candidate->json_n) : strdup("");
                    ipc_unlock();
                    return out->json ? 1 : 0;
                }
                int stopping = state->stop;
                ipc_unlock();
                if (stopping) return 0;
            }
        } else {
            if (local_sequence > EVENTS_KEEP && *cursor < local_sequence - EVENTS_KEEP)
                *cursor = local_sequence - EVENTS_KEEP;
            while (*cursor < local_sequence) {
                const Event* candidate = &local_ring[++*cursor % EVENTS_KEEP];
                if (conversation && strcmp(candidate->conversation, conversation)) continue;
                out->sequence = candidate->sequence;
                memcpy(out->type, candidate->type, sizeof out->type);
                memcpy(out->conversation, candidate->conversation, sizeof out->conversation);
                out->json = strdup(candidate->json);
                return out->json ? 1 : 0;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &deadline);
        long current = deadline.tv_sec * 1000L + deadline.tv_nsec / 1000000L;
        remaining = ends - current;
        if (remaining <= 0) return 0;
        event_sleep(remaining < 20 ? (int)remaining : 20);
    }
}

void events_free(Event* event) {
    free(event->json);
    event->json = NULL;
}

size_t events_clip(const char* text, size_t n) {
    if (n <= EVENTS_TEXT_BYTES) return n;
    size_t cut = EVENTS_TEXT_BYTES;
    while (cut > 0 && ((unsigned char)text[cut] & 0xC0) == 0x80) cut--; /* back to the start of a character */
    return cut;
}
