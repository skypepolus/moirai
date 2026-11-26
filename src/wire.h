#ifndef MOIRAI_WIRE_H
#define MOIRAI_WIRE_H

/* Client side of the Moirae transport (ananke/docs/PROTOCOL.md). */

#include <stddef.h>

#include "buf.h"

/* Frames one user turn for the input frontend: STX segments ETX. */
void wire_encode(Buf* out, const char* text, size_t n);
void wire_encode_segment(Buf* out, int started, int control,
                         const char* text, size_t n);
void wire_finish(Buf* out);

typedef enum {
    WIRE_READY,    /* SOH */
    WIRE_BEGIN,    /* STX */
    WIRE_TEXT,     /* data: UTF-8 */
    WIRE_CONTROL,  /* data: control token name */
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
