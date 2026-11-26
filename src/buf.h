#ifndef MOIRAI_BUF_H
#define MOIRAI_BUF_H

#include <stddef.h>

/* Growable byte buffer; p is always NUL-terminated once anything was written. */
typedef struct {
    char* p;
    size_t n, cap;
} Buf;

typedef struct {
    const char* p;
    size_t n;
} Str;

#define STR(s) ((Str){(s), sizeof(s) - 1})

void buf_put(Buf* b, const void* data, size_t n);
void buf_put_str(Buf* b, Str value);
void buf_puts(Buf* b, const char* s);
void buf_putc(Buf* b, int c);
void buf_printf(Buf* b, const char* fmt, ...);
void buf_free(Buf* b);

#endif
