#include "buf.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void reserve(Buf* b, size_t extra) {
    if (b->n + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + extra + 1) cap *= 2;
    char* p = realloc(b->p, cap);
    if (!p) {
        fputs("moirai: out of memory\n", stderr);
        abort();
    }
    b->p = p;
    b->cap = cap;
}

void buf_put(Buf* b, const void* data, size_t n) {
    reserve(b, n);
    if (n) memcpy(b->p + b->n, data, n);
    b->n += n;
    b->p[b->n] = '\0';
}

void buf_puts_dynamic(Buf* b, const char* s) { buf_put(b, s, strlen(s)); }
void buf_put_str(Buf* b, Str value) { buf_put(b, value.p, value.n); }

void buf_putc(Buf* b, int c) {
    char ch = (char)c;
    buf_put(b, &ch, 1);
}

void buf_printf(Buf* b, const char* fmt, ...) {
    va_list ap, copy;
    va_start(ap, fmt);
    va_copy(copy, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n > 0) {
        reserve(b, (size_t)n);
        vsnprintf(b->p + b->n, (size_t)n + 1, fmt, copy);
        b->n += (size_t)n;
    }
    va_end(copy);
}

void buf_free(Buf* b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

char* str_dup_n(const char* s, size_t n) {
    if (!s) return NULL;
    char* copy = malloc(n + 1);
    if (!copy) {
        fputs("moirai: out of memory\n", stderr);
        abort();
    }
    memcpy(copy, s, n);
    copy[n] = '\0';
    return copy;
}
