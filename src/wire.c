#include "wire.h"

#include "images.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "moirae_wire.h"

#define WIRE_GS 0x1D
#define WIRE_FS 0x1C
#define STX 0x02
#define ETX 0x03
#define EOT 0x04
#define SOH 0x01
#define ETB 0x17
#define CAN 0x18

/* Appends text as RS runs, with each byte that is not text as its own US segment. */
static void put_text_segments(Buf* out, const char* text, size_t n) {
    const uint8_t* s = (const uint8_t*)text;
    int open = 0;
    for (size_t i = 0; i < n;) {
        int len = moirae_wire_utf8(s + i, n - i);
        if (len > 0) {
            if (!open) buf_putc(out, MOIRAE_WIRE_RS);
            open = 1;
            buf_put(out, s + i, (size_t)len);
            i += (size_t)len;
        } else {
            if (open) buf_putc(out, MOIRAE_WIRE_SUB);
            open = 0;
            buf_putc(out, MOIRAE_WIRE_US);
            buf_printf(out, "\\x%02X", s[i]);
            buf_putc(out, MOIRAE_WIRE_SUB);
            i++;
        }
    }
    if (open) buf_putc(out, MOIRAE_WIRE_SUB);
}

void wire_encode(Buf* out, const char* text, size_t n) {
    buf_putc(out, STX);
    put_text_segments(out, text, n);
    buf_putc(out, ETX);
}

void wire_encode_marked(Buf* out, const char* prompt, size_t n) {
    buf_putc(out, STX);
    size_t i = 0;
    while (i < n) {
        size_t run = i;
        while (run < n && (unsigned char)prompt[run] != (unsigned char)WIRE_MARK_OPEN &&
               (unsigned char)prompt[run] != (unsigned char)WIRE_PICTURE_OPEN)
            run++;
        put_text_segments(out, prompt + i, run - i);
        if (run == n) break;
        int picture = (unsigned char)prompt[run] == (unsigned char)WIRE_PICTURE_OPEN;
        char close = picture ? WIRE_PICTURE_CLOSE : WIRE_MARK_CLOSE;
        size_t name = run + 1, end = name;
        while (end < n && (unsigned char)prompt[end] != (unsigned char)close) end++;
        buf_putc(out, picture ? WIRE_FS : WIRE_GS);
        buf_put(out, prompt + name, end - name);
        buf_putc(out, MOIRAE_WIRE_SUB);
        i = end < n ? end + 1 : n;
    }
    buf_putc(out, ETX);
}

/* Appends text, replacing each byte a rendered prompt uses as a marker, and dropping the characters a
 * picture marker is made of unless `pictures`, which turns the markers into the prompt's own. */
static void put_text(Buf* out, const char* text, size_t n, int pictures) {
    size_t from = 0;
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)text[i];
        char name[PICTURE_NAME_N + 1];
        if (pictures && picture_marker_at(text, n, i, name)) {
            buf_put(out, text + from, i - from);
            buf_putc(out, WIRE_PICTURE_OPEN);
            buf_put(out, name, PICTURE_NAME_N);
            buf_putc(out, WIRE_PICTURE_CLOSE);
            i += PICTURE_MARKER_N;
            from = i;
        } else if (n - i >= 3 && c == 0xEE && (!memcmp(text + i, PICTURE_OPEN, 3) || !memcmp(text + i, PICTURE_CLOSE, 3))) {
            buf_put(out, text + from, i - from);
            i += 3;
            from = i;
        } else if (c == (unsigned char)WIRE_MARK_OPEN || c == (unsigned char)WIRE_MARK_CLOSE ||
                   c == (unsigned char)WIRE_PICTURE_OPEN || c == (unsigned char)WIRE_PICTURE_CLOSE) {
            buf_put(out, text + from, i - from);
            buf_puts(out, "\xEF\xBF\xBD");
            i++;
            from = i;
        } else {
            i++;
        }
    }
    buf_put(out, text + from, n - from);
}

void wire_put_text(Buf* out, const char* text, size_t n) { put_text(out, text, n, 0); }

void wire_put_user_text(Buf* out, const char* text, size_t n) { put_text(out, text, n, 1); }

void wire_encode_segment(Buf* out, int started, int control,
                         const char* text, size_t n) {
    if (!started) buf_putc(out, STX);
    if (control) {
        buf_putc(out, WIRE_GS);
        buf_put(out, text, n);
        buf_putc(out, MOIRAE_WIRE_SUB);
    } else {
        /* Text may hold any byte, including ones that would end the segment or start a control token. */
        put_text_segments(out, text, n);
    }
}

void wire_finish(Buf* out) { buf_putc(out, ETX); }

void wire_parser_init(WireParser* p) { memset(p, 0, sizeof *p); }

void wire_parser_free(WireParser* p) { buf_free(&p->seg); }

/* Appends one byte of reply text and moves every complete character to out.
 * A held incomplete tail waits for the next byte; invalid bytes become U+FFFD. */
static void push_byte(WireParser* p, unsigned char b, Buf* out) {
    p->pend[p->npend++] = b;
    while (p->npend > 0) {
        int len = moirae_wire_utf8(p->pend, p->npend);
        if (len == 0) return;
        size_t used = len > 0 ? (size_t)len : 1;
        if (len > 0) buf_put(out, p->pend, used);
        else buf_puts(out, "\xEF\xBF\xBD");
        p->npend -= used;
        memmove(p->pend, p->pend + used, p->npend);
    }
}

static void finish_segment(WireParser* p, WireHandler h, void* ctx) {
    int kind = p->segment;
    p->segment = 0;
    if (kind == MOIRAE_WIRE_PROGRESS || kind == MOIRAE_WIRE_PREFILL) {
        h(ctx, kind == MOIRAE_WIRE_PROGRESS ? WIRE_PROGRESS : WIRE_PREFILL,
          p->seg.p ? p->seg.p : "", p->seg.n);
    } else if (kind == WIRE_GS) {
        /* A held incomplete character ends before a control token; see wire.py. */
        if (p->npend) {
            h(ctx, WIRE_TEXT, "\xEF\xBF\xBD", 3);
            p->npend = 0;
        }
        h(ctx, WIRE_CONTROL, p->seg.p ? p->seg.p : "", p->seg.n);
    } else {
        Buf text = {0};
        if (kind == MOIRAE_WIRE_RS) {
            for (size_t i = 0; i < p->seg.n; i++) push_byte(p, (unsigned char)p->seg.p[i], &text);
        } else if (p->seg.n >= 4 && p->seg.p[0] == '\\' && p->seg.p[1] == 'x') {
            unsigned v;
            if (sscanf(p->seg.p + 2, "%2x", &v) == 1) push_byte(p, (unsigned char)v, &text);
        }
        if (text.n) h(ctx, WIRE_TEXT, text.p, text.n);
        buf_free(&text);
    }
    p->seg.n = 0;
}

void wire_feed(WireParser* p, const unsigned char* data, size_t n, WireHandler h, void* ctx) {
    for (size_t i = 0; i < n; i++) {
        unsigned char b = data[i];
        if (p->segment) {
            if (b == MOIRAE_WIRE_SUB) finish_segment(p, h, ctx);
            else buf_putc(&p->seg, b);
        } else if (!p->in_reply) {
            if (b == STX) {
                p->in_reply = 1;
                h(ctx, WIRE_BEGIN, "", 0);
            } else if (b == SOH) {
                h(ctx, WIRE_READY, "", 0);
            } else if (b == EOT) {
                h(ctx, WIRE_EOT, "", 0);
            } else if (b == MOIRAE_WIRE_PROGRESS || b == MOIRAE_WIRE_PREFILL) {
                p->segment = b;
                p->seg.n = 0;
            }
        } else if (b == MOIRAE_WIRE_RS || b == WIRE_GS || b == MOIRAE_WIRE_US) {
            p->segment = b;
            p->seg.n = 0;
        } else if (b == ETX || b == ETB || b == CAN) {
            if (p->npend) {
                h(ctx, WIRE_TEXT, "\xEF\xBF\xBD", 3);
                p->npend = 0;
            }
            p->in_reply = 0;
            h(ctx, WIRE_END, (const char*)&data[i], 1);
        }
    }
}
