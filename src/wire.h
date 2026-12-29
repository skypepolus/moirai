#ifndef MOIRAI_WIRE_H
#define MOIRAI_WIRE_H

/* Client side of the Moirae transport (ananke/docs/PROTOCOL.md). */

#include <stddef.h>

#include "buf.h"

/* Frames one user turn for the input frontend: STX segments ETX. */
void wire_encode(Buf* out, const char* text, size_t n);

/*
 * A rendered prompt writes each of the template's own special tokens between
 * these two bytes, which never occur in UTF-8; wire_encode_marked frames them
 * as control tokens and everything else as text. A message must not carry them:
 * wire_put_text replaces them, so message text can never name a control token.
 */
#define WIRE_MARK_OPEN '\xFF'
#define WIRE_MARK_CLOSE '\xFE'
/* A picture of a user message sits between these two, the same way: wire_encode_marked frames it as FS name SUB. */
#define WIRE_PICTURE_OPEN '\xFD'
#define WIRE_PICTURE_CLOSE '\xFC'
void wire_encode_marked(Buf* out, const char* prompt, size_t n);
/* Appends message text with any marker byte replaced by U+FFFD and the characters of a picture marker dropped. */
void wire_put_text(Buf* out, const char* text, size_t n);
/* The same for a user message, whose picture markers (images.h) become the prompt's picture markers. */
void wire_put_user_text(Buf* out, const char* text, size_t n);
void wire_encode_segment(Buf* out, int started, int control,
                         const char* text, size_t n);
void wire_finish(Buf* out);

typedef enum {
    WIRE_READY,    /* SOH */
    WIRE_BEGIN,    /* STX */
    WIRE_TEXT,     /* data: UTF-8 */
    WIRE_CONTROL,  /* data: control token name */
    WIRE_PROGRESS, /* data: current/total token counts */
    WIRE_PREFILL,  /* the work is entirely in the new prompt */
    WIRE_END,      /* data[0]: 0x03 ETX, 0x17 ETB or 0x18 CAN */
    WIRE_EOT
} WireEvent;

typedef void (*WireHandler)(void* ctx, WireEvent ev, const char* data, size_t n);

typedef struct {
    int in_reply;
    int segment;  /* 0, or the RS, GS or US that opened the open segment */
    Buf seg;
    unsigned char pend[4];
    size_t npend;
} WireParser;

void wire_parser_init(WireParser* p);
void wire_parser_free(WireParser* p);
void wire_feed(WireParser* p, const unsigned char* data, size_t n, WireHandler h, void* ctx);

#endif
