#ifndef MOIRAI_IMAGES_H
#define MOIRAI_IMAGES_H

/*
 * Pictures in chat messages: moirai/images.py in C.
 *
 * A request carries a picture as a base64 `data:` URL in an `image_url` content part. The gateway keeps the
 * bytes in a bounded in-memory store under the first 32 hex digits of their SHA-256, and puts a marker in the
 * message text where the picture belongs: U+E002, the 32 digits, U+E003 (written as UTF-8 here, so a
 * conversation record holds the same text for either gateway). Message text never holds the two characters:
 * picture_clean removes them from every text a client sends, so only picture_add makes a marker. The bytes go
 * into the engine session (images/incoming/<name>, read by the input frontend's `FS name SUB` segment) when
 * a prompt that holds the marker is sent.
 */

#include <stddef.h>
#include <stdint.h>

#include "buf.h"

#define PICTURE_OPEN "\xEE\x80\x82"
#define PICTURE_CLOSE "\xEE\x80\x83"
#define PICTURE_NAME_N 32
#define PICTURE_MARKER_N (3 + PICTURE_NAME_N + 3)
#define PICTURE_MAX_BYTES (16u * 1024 * 1024)
#define PICTURE_MAX_COUNT 16 /* per request */
#define PICTURE_STORE_BYTES (256u * 1024 * 1024)
/* What a picture costs a context window at most: 1,280 tokens, plus <|vision_start|> and <|vision_end|>. */
#define PICTURE_TOKENS 1282
#define PICTURE_PLACEHOLDER "[picture]"

/* Appends the text without the characters a marker is made of. */
void picture_clean(Buf* out, const char* text, size_t n);

/* The bytes of a base64 `data:image/...` URL, in a malloc'd buffer; NULL, with the reason in *why, when it is
 * not one the gateway takes. Pictures are never fetched from the network. */
uint8_t* picture_decode_url(const char* url, size_t n, size_t* size, const char** why);

/* Keeps the picture and appends its marker to out. */
void picture_add(Buf* out, const uint8_t* data, size_t size);

/* The name of the picture whose marker starts at text[i], or 0 when none does. */
int picture_marker_at(const char* text, size_t n, size_t i, char name[PICTURE_NAME_N + 1]);

/* The number of markers in the text. */
size_t picture_count(const char* text, size_t n);

/* Appends the text with each marker as "[picture]": for what cannot see them, summaries and searches. */
void picture_placeholder(Buf* out, const char* text, size_t n);

/* Appends the text without its markers; returns how many there were. */
size_t picture_strip(Buf* out, const char* text, size_t n);

/* Puts the picture where the input frontend reads it: <session_directory>/images/incoming/<name>.
 * Returns 0, or -1 with the reason in err. */
int picture_stage(const char* session_directory, const char* name, char* err, size_t errlen);

#endif
