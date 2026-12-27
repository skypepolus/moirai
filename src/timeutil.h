#ifndef MOIRAI_TIMEUTIL_H
#define MOIRAI_TIMEUTIL_H

/* Times as the clock and timer MCP servers write and read them: ISO 8601 with a UTC offset. */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* "2026-11-29T06:50:05-06:00" for a time, in the process's current time zone (TZ). */
static void format_time(double when, char* out, size_t size) {
    time_t t = (time_t)floor(when);
    struct tm local;
    localtime_r(&t, &local);
    long offset = local.tm_gmtoff;
    char sign = offset < 0 ? '-' : '+';
    if (offset < 0) offset = -offset;
    snprintf(out, size, "%04d-%02d-%02dT%02d:%02d:%02d%c%02ld:%02ld", local.tm_year + 1900, local.tm_mon + 1,
             local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec, sign, offset / 3600, offset % 3600 / 60);
}

/* A time: YYYY-MM-DDTHH:MM[:SS], in the current time zone unless it ends in Z or +HH:MM or -HH:MM. */
static int parse_time(const char* text, double* when) {
    int year, month, day, hour, minute, second = 0, used = 0;
    if (sscanf(text, "%4d-%2d-%2dT%2d:%2d%n", &year, &month, &day, &hour, &minute, &used) != 5) return -1;
    const char* rest = text + used;
    if (*rest == ':') {
        int consumed = 0;
        if (sscanf(rest, ":%2d%n", &second, &consumed) != 1) return -1;
        rest += consumed;
    }
    if (month < 1 || month > 12 || day < 1 || day > 31 || hour > 23 || minute > 59 || second > 59 || year < 2000 ||
        year > 2200 || hour < 0 || minute < 0 || second < 0)
        return -1;
    struct tm parts = {0};
    parts.tm_year = year - 1900;
    parts.tm_mon = month - 1;
    parts.tm_mday = day;
    parts.tm_hour = hour;
    parts.tm_min = minute;
    parts.tm_sec = second;
    if (!*rest) {
        parts.tm_isdst = -1;
        time_t t = mktime(&parts);
        if (t == (time_t)-1) return -1;
        *when = (double)t;
        return 0;
    }
    long offset = 0;
    if (!strcmp(rest, "Z")) {
        offset = 0;
    } else {
        int sign = *rest == '+' ? 1 : *rest == '-' ? -1 : 0, oh, om;
        char tail;
        if (!sign || sscanf(rest + 1, "%2d:%2d%c", &oh, &om, &tail) != 2 || strlen(rest) != 6 || oh > 23 || om > 59)
            return -1;
        offset = sign * (oh * 3600L + om * 60L);
    }
    time_t t = timegm(&parts);
    if (t == (time_t)-1) return -1;
    *when = (double)t - (double)offset;
    return 0;
}

#endif
