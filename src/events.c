#include "events.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "buf.h"
#include "json.h"

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t arrived = PTHREAD_COND_INITIALIZER;
static Event ring[EVENTS_KEEP];
static unsigned long sequence, calls;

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
    pthread_mutex_lock(&lock);
    unsigned long number = ++sequence;
    Buf json = {0};
    buf_puts(&json, "{\"type\":");
    json_put_string(&json, type, strlen(type));
    buf_printf(&json, ",\"sequence\":%lu,\"time\":", number);
    json_put_string(&json, when, strlen(when));
    if (fields && *fields) {
        buf_putc(&json, ',');
        buf_puts(&json, fields);
    }
    buf_putc(&json, '}');
    Event* slot = &ring[number % EVENTS_KEEP];
    free(slot->json);
    slot->sequence = number;
    snprintf(slot->type, sizeof slot->type, "%s", type);
    snprintf(slot->conversation, sizeof slot->conversation, "%s", conversation ? conversation : "");
    slot->json = json.p;
    pthread_cond_broadcast(&arrived);
    pthread_mutex_unlock(&lock);
}

unsigned long events_newest(void) {
    pthread_mutex_lock(&lock);
    unsigned long newest = sequence;
    pthread_mutex_unlock(&lock);
    return newest;
}

unsigned long events_next_call(void) {
    pthread_mutex_lock(&lock);
    unsigned long call = ++calls;
    pthread_mutex_unlock(&lock);
    return call;
}

int events_next(unsigned long* cursor, const char* conversation, int timeout_ms, Event* out) {
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += timeout_ms / 1000;
    deadline.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&lock);
    for (;;) {
        if (sequence > EVENTS_KEEP && *cursor < sequence - EVENTS_KEEP) *cursor = sequence - EVENTS_KEEP;
        while (*cursor < sequence) {
            const Event* candidate = &ring[++*cursor % EVENTS_KEEP];
            if (conversation && strcmp(candidate->conversation, conversation)) continue;
            out->sequence = candidate->sequence;
            memcpy(out->type, candidate->type, sizeof out->type);
            memcpy(out->conversation, candidate->conversation, sizeof out->conversation);
            out->json = strdup(candidate->json);
            pthread_mutex_unlock(&lock);
            return 1;
        }
        if (pthread_cond_timedwait(&arrived, &lock, &deadline) != 0) {
            pthread_mutex_unlock(&lock);
            return 0;
        }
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
