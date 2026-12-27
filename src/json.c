#include "json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DEPTH 64

typedef struct {
    const char* p;
    const char* end;
} Cursor;

/* The length of the number at p as RFC 8259 spells it (-?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?), or 0. */
static size_t number_length(const char* p, const char* end) {
    const char* start = p;
    if (p < end && *p == '-') p++;
    if (p >= end || *p < '0' || *p > '9') return 0;
    if (*p == '0') p++;
    else while (p < end && *p >= '0' && *p <= '9') p++;
    if (p < end && *p == '.') {
        const char* digits = ++p;
        while (p < end && *p >= '0' && *p <= '9') p++;
        if (p == digits) return 0;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        p++;
        if (p < end && (*p == '+' || *p == '-')) p++;
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9') p++;
        if (p == digits) return 0;
    }
    return (size_t)(p - start);
}

static JVal* parse_value(Cursor* c, int depth);

static void skip_ws(Cursor* c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) c->p++;
}

static JVal* make(JType t) {
    JVal* v = calloc(1, sizeof *v);
    if (v) v->type = t;
    return v;
}

void json_free(JVal* v) {
    if (!v) return;
    for (size_t i = 0; i < v->count; i++) {
        json_free(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v->key_lens);
    free(v->str);
    free(v->num_text);
    free(v);
}

static void put_utf8(Buf* b, unsigned long cp) {
    if (cp < 0x80) {
        buf_putc(b, (int)cp);
    } else if (cp < 0x800) {
        buf_putc(b, (int)(0xC0 | (cp >> 6)));
        buf_putc(b, (int)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        buf_putc(b, (int)(0xE0 | (cp >> 12)));
        buf_putc(b, (int)(0x80 | ((cp >> 6) & 0x3F)));
        buf_putc(b, (int)(0x80 | (cp & 0x3F)));
    } else {
        buf_putc(b, (int)(0xF0 | (cp >> 18)));
        buf_putc(b, (int)(0x80 | ((cp >> 12) & 0x3F)));
        buf_putc(b, (int)(0x80 | ((cp >> 6) & 0x3F)));
        buf_putc(b, (int)(0x80 | (cp & 0x3F)));
    }
}

static int hex4(const char* s, unsigned long* out) {
    unsigned long v = 0;
    for (int i = 0; i < 4; i++) {
        char ch = s[i];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= (unsigned long)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= (unsigned long)(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= (unsigned long)(ch - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

/* Parses a string at c->p (on the opening quote) into b. */
static int parse_string(Cursor* c, Buf* b) {
    c->p++;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') return 1;
        if (ch < 0x20) return 0;
        if (ch != '\\') {
            buf_putc(b, ch);
            continue;
        }
        if (c->p >= c->end) return 0;
        char e = *c->p++;
        switch (e) {
            case '"': case '\\': case '/': buf_putc(b, e); break;
            case 'b': buf_putc(b, '\b'); break;
            case 'f': buf_putc(b, '\f'); break;
            case 'n': buf_putc(b, '\n'); break;
            case 'r': buf_putc(b, '\r'); break;
            case 't': buf_putc(b, '\t'); break;
            case 'u': {
                unsigned long cp, lo;
                if (c->end - c->p < 4 || !hex4(c->p, &cp)) return 0;
                c->p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u' &&
                        hex4(c->p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        c->p += 6;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else {
                        cp = 0xFFFD;
                    }
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    cp = 0xFFFD;
                }
                put_utf8(b, cp);
                break;
            }
            default: return 0;
        }
    }
    return 0;
}

static int push(JVal* v, char* key, size_t key_n, JVal* item) {
    JVal** items = realloc(v->items, (v->count + 1) * sizeof *items);
    if (!items) return 0;
    v->items = items;
    if (v->type == J_OBJ) {
        char** keys = realloc(v->keys, (v->count + 1) * sizeof *keys);
        if (!keys) return 0;
        v->keys = keys;
        size_t* key_lens = realloc(v->key_lens, (v->count + 1) * sizeof *key_lens);
        if (!key_lens) return 0;
        v->key_lens = key_lens;
        v->keys[v->count] = key;
        v->key_lens[v->count] = key_n;
    }
    v->items[v->count++] = item;
    return 1;
}

static JVal* parse_container(Cursor* c, int depth, int is_obj) {
    JVal* v = make(is_obj ? J_OBJ : J_ARR);
    char close = is_obj ? '}' : ']';
    if (!v) return NULL;
    c->p++;
    skip_ws(c);
    if (c->p < c->end && *c->p == close) {
        c->p++;
        return v;
    }
    for (;;) {
        char* key = NULL;
        size_t key_n = 0;
        skip_ws(c);
        if (is_obj) {
            Buf kb = {0};
            if (c->p >= c->end || *c->p != '"' || !parse_string(c, &kb)) {
                buf_free(&kb);
                goto fail;
            }
            key_n = kb.n;
            key = kb.p ? kb.p : strdup("");
            skip_ws(c);
            if (c->p >= c->end || *c->p != ':') {
                free(key);
                goto fail;
            }
            c->p++;
        }
        JVal* item = parse_value(c, depth + 1);
        if (!item || !push(v, key, key_n, item)) {
            json_free(item);
            free(key);
            goto fail;
        }
        skip_ws(c);
        if (c->p >= c->end) goto fail;
        if (*c->p == ',') {
            c->p++;
            continue;
        }
        if (*c->p == close) {
            c->p++;
            return v;
        }
        goto fail;
    }
fail:
    json_free(v);
    return NULL;
}

static int match_n(Cursor* c, const char* word, size_t n) {
    if ((size_t)(c->end - c->p) < n || memcmp(c->p, word, n) != 0) return 0;
    c->p += n;
    return 1;
}

/* Consumes a literal such as "true" if the input continues with it. */
#define match(c, literal) match_n((c), (literal), sizeof(literal) - 1)

static JVal* parse_value(Cursor* c, int depth) {
    if (depth > MAX_DEPTH) return NULL;
    skip_ws(c);
    if (c->p >= c->end) return NULL;
    JVal* v;
    switch (*c->p) {
        case '{': return parse_container(c, depth, 1);
        case '[': return parse_container(c, depth, 0);
        case '"': {
            Buf b = {0};
            if (!parse_string(c, &b)) {
                buf_free(&b);
                return NULL;
            }
            v = make(J_STR);
            if (!v) {
                buf_free(&b);
                return NULL;
            }
            v->len = b.n;
            v->str = b.p ? b.p : strdup("");
            return v;
        }
        case 't': case 'f':
            v = make(J_BOOL);
            if (v && match(c, "true")) v->boolean = 1;
            else if (v && match(c, "false")) v->boolean = 0;
            else { free(v); return NULL; }
            return v;
        case 'n':
            if (!match(c, "null")) return NULL;
            return make(J_NULL);
        default: {
            char* end;
            char tmp[64];
            size_t n = number_length(c->p, c->end);
            if (n == 0 || n >= sizeof tmp) return NULL;
            memcpy(tmp, c->p, n);
            tmp[n] = '\0';
            double d = strtod(tmp, &end);
            /* A number too large for a double is no value this program could write back as JSON. */
            if (*end || !isfinite(d)) return NULL;
            c->p += n;
            v = make(J_NUM);
            if (v) {
                v->num = d;
                v->num_text = str_dup_n(tmp, n);
            }
            return v;
        }
    }
}

JVal* json_parse(const char* text, size_t len) {
    Cursor c = {text, text + len};
    JVal* v = parse_value(&c, 0);
    if (!v) return NULL;
    skip_ws(&c);
    if (c.p != c.end) {
        json_free(v);
        return NULL;
    }
    return v;
}

JVal* json_parse_str(const char* text) {
    if (!text) return NULL;
    return json_parse(text, strlen(text));
}

const JVal* json_get(const JVal* obj, const char* key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (size_t i = 0; i < obj->count; i++)
        if (strcmp(obj->keys[i], key) == 0) return obj->items[i];
    return NULL;
}

const char* json_str(const JVal* v) { return v && v->type == J_STR ? v->str : NULL; }

void json_put_string(Buf* out, const char* s, size_t n) {
    buf_putc(out, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        switch (ch) {
            case '"': buf_puts(out, "\\\""); break;
            case '\\': buf_puts(out, "\\\\"); break;
            case '\n': buf_puts(out, "\\n"); break;
            case '\r': buf_puts(out, "\\r"); break;
            case '\t': buf_puts(out, "\\t"); break;
            default:
                if (ch < 0x20) buf_printf(out, "\\u%04x", ch);
                else buf_putc(out, ch);
        }
    }
    buf_putc(out, '"');
}

void json_put_value(Buf* out, const JVal* value) {
    if (!value) {
        buf_puts(out, "null");
        return;
    }

    if (value->type == J_NULL) buf_puts(out, "null");
    else if (value->type == J_BOOL) buf_puts(out, value->boolean ? "true" : "false");
    else if (value->type == J_NUM) buf_printf(out, "%.17g", value->num);
    else if (value->type == J_STR) json_put_string(out, value->str, value->len);
    else if (value->type == J_ARR) {
        buf_putc(out, '[');
        for (size_t i = 0; i < value->count; i++) {
            if (i) buf_putc(out, ',');
            json_put_value(out, value->items[i]);
        }
        buf_putc(out, ']');
    } else {
        buf_putc(out, '{');
        for (size_t i = 0; i < value->count; i++) {
            if (i) buf_putc(out, ',');
            json_put_string(out, value->keys[i], value->key_lens[i]);
            buf_putc(out, ':');
            json_put_value(out, value->items[i]);
        }
        buf_putc(out, '}');
    }
}

void json_put_value_spaced(Buf* out, const JVal* value) {
    if (!value || value->type == J_NULL || value->type == J_BOOL ||
        value->type == J_NUM || value->type == J_STR) {
        json_put_value(out, value);
        return;
    }
    if (value->type == J_ARR) {
        buf_putc(out, '[');
        for (size_t i = 0; i < value->count; i++) {
            if (i) buf_puts(out, ", ");
            json_put_value_spaced(out, value->items[i]);
        }
        buf_putc(out, ']');
        return;
    }
    buf_putc(out, '{');
    for (size_t i = 0; i < value->count; i++) {
        if (i) buf_puts(out, ", ");
        json_put_string(out, value->keys[i], value->key_lens[i]);
        buf_puts(out, ": ");
        json_put_value_spaced(out, value->items[i]);
    }
    buf_putc(out, '}');
}

void json_put_value_sorted_spaced(Buf* out, const JVal* value) {
    if (!value || value->type == J_NULL || value->type == J_BOOL ||
        value->type == J_NUM || value->type == J_STR) {
        json_put_value(out, value);
        return;
    }
    if (value->type == J_ARR) {
        buf_putc(out, '[');
        for (size_t i = 0; i < value->count; i++) {
            if (i) buf_puts(out, ", ");
            json_put_value_sorted_spaced(out, value->items[i]);
        }
        buf_putc(out, ']');
        return;
    }
    /* Insertion sort of indexes: schemas are small and this avoids qsort_r portability. */
    size_t* order = malloc((value->count ? value->count : 1) * sizeof *order);
    if (!order) abort();
    for (size_t i = 0; i < value->count; i++) {
        size_t j = i;
        while (j > 0 && strcmp(value->keys[order[j - 1]], value->keys[i]) > 0) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = i;
    }
    buf_putc(out, '{');
    for (size_t i = 0; i < value->count; i++) {
        if (i) buf_puts(out, ", ");
        json_put_string(out, value->keys[order[i]], value->key_lens[order[i]]);
        buf_puts(out, ": ");
        json_put_value_sorted_spaced(out, value->items[order[i]]);
    }
    buf_putc(out, '}');
    free(order);
}

static int key_compare(const void* left, const void* right) {
    const char* const* a = left;
    const char* const* b = right;
    return strcmp(*a, *b);
}

void json_put_canonical(Buf* out, const JVal* value) {
    if (value && value->type == J_NUM) {
        if (value->num_text && !strpbrk(value->num_text, ".eE"))
            buf_printf(out, "%.0f", value->num);
        else {
            char formatted[64];
            snprintf(formatted, sizeof formatted, "%.15g", value->num);
            buf_puts(out, formatted);
            if (value->num_text && !strpbrk(formatted, ".eE")) buf_puts(out, ".0");
        }
        return;
    }
    if (!value || (value->type != J_OBJ && value->type != J_ARR)) {
        json_put_value(out, value);
        return;
    }
    if (value->type == J_ARR) {
        buf_putc(out, '[');
        for (size_t i = 0; i < value->count; i++) {
            if (i) buf_putc(out, ',');
            json_put_canonical(out, value->items[i]);
        }
        buf_putc(out, ']');
        return;
    }
    size_t* order = malloc(value->count * sizeof *order);
    char** keys = malloc(value->count * sizeof *keys);
    if (!order || !keys) abort();
    for (size_t i = 0; i < value->count; i++) {
        order[i] = i;
        keys[i] = value->keys[i];
    }
    qsort(keys, value->count, sizeof *keys, key_compare);
    buf_putc(out, '{');
    for (size_t i = 0; i < value->count; i++) {
        size_t index = 0;
        while (index < value->count &&
               strcmp(value->keys[order[index]], keys[i]) != 0) index++;
        if (i) buf_putc(out, ',');
        json_put_string(out, keys[i], value->key_lens[order[index]]);
        buf_putc(out, ':');
        const JVal* child = value->items[order[index]];
        if (child && child->type == J_OBJ) json_put_canonical(out, child);
        else json_put_canonical(out, child);
    }
    buf_putc(out, '}');
    free(keys);
    free(order);
}

void json_put_str(Buf* out, const char* s) {
    json_put_string(out, s, strlen(s));
}

void json_put_jstr(Buf* out, const JVal* v) {
    if (v && v->type == J_STR) json_put_string(out, v->str, v->len);
    else buf_puts(out, "null");
}
