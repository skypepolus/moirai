#ifndef MOIRAI_JSON_H
#define MOIRAI_JSON_H

#include <stddef.h>

#include "buf.h"

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } JType;

typedef struct JVal {
    JType type;
    double num;           /* J_NUM */
    char* num_text;       /* original JSON spelling, when parsed */
    int boolean;          /* J_BOOL */
    char* str;            /* J_STR, NUL-terminated; len may be shorter if it holds NUL */
    size_t len;           /* J_STR length */
    struct JVal** items;  /* J_ARR elements, J_OBJ values */
    char** keys;          /* J_OBJ keys */
    size_t* key_lens;     /* J_OBJ key lengths, parallel to keys */
    size_t count;
} JVal;

/* Returns NULL on malformed input. */
JVal* json_parse(const char* text, size_t len);
/* Like json_parse, but text is NUL-terminated and its length is computed once. */
JVal* json_parse_str(const char* text);
void json_free(JVal* v);
const JVal* json_get(const JVal* obj, const char* key);
const char* json_str(const JVal* v); /* NULL unless v is a string */

/* Appends s as a quoted JSON string. s must be UTF-8. */
void json_put_string(Buf* out, const char* s, size_t n);
/* Like json_put_string, but s is NUL-terminated and its length is computed once. */
void json_put_str(Buf* out, const char* s);
/* Writes a J_STR JVal as a quoted JSON string using the stored length. */
void json_put_jstr(Buf* out, const JVal* v);
void json_put_value(Buf* out, const JVal* value);
void json_put_value_spaced(Buf* out, const JVal* value);
/* Like json_put_value_spaced, with object keys in byte order at every level. */
void json_put_value_sorted_spaced(Buf* out, const JVal* value);
void json_put_canonical(Buf* out, const JVal* value);

#endif
