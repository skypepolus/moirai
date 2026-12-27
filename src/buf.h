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

/* A string literal and its length, for functions that take a pointer and a size_t. */
#define LIT(s) (s), (sizeof(s) - 1)

void buf_put(Buf* b, const void* data, size_t n);
void buf_put_str(Buf* b, Str value);
/* Appends a NUL-terminated string. A string literal's length is known at compile time. */
void buf_puts_dynamic(Buf* b, const char* s);
#if defined(__GNUC__) || defined(__clang__)
#define buf_puts(b, s) \
    (__builtin_constant_p(s) ? buf_put((b), (s), sizeof(s) - 1) : buf_puts_dynamic((b), (s)))
#else
#define buf_puts(b, s) buf_puts_dynamic((b), (s))
#endif
void buf_putc(Buf* b, int c);
void buf_printf(Buf* b, const char* fmt, ...);
void buf_free(Buf* b);

/* A malloc'd copy of the first n bytes of s plus a NUL; unlike strdup, s is not scanned. */
char* str_dup_n(const char* s, size_t n);

#endif
