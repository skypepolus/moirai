#include "qwen_tools.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

void qwen_frame_reset(QwenFrame* frame) {
    frame->opened = frame->nonblank = frame->stray = frame->inside = frame->framing = 0;
    frame->framing_at = frame->closed = 0;
    frame->text.n = 0;
    frame->bodies.n = 0;
}

void qwen_frame_free(QwenFrame* frame) {
    buf_free(&frame->text);
    buf_free(&frame->bodies);
}

static int blank(const char* s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isspace((unsigned char)s[i])) return 0;
    return 1;
}

static void note_framing(QwenFrame* frame) {
    if (frame->framing) return;
    frame->framing = 1;
    frame->framing_at = frame->closed;
}

int qwen_frame_piece(QwenFrame* frame, int is_control, const char* s, size_t n) {
    int opening = is_control && n == 11 && !memcmp(s, "<tool_call>", 11);
    int closing = is_control && n == 12 && !memcmp(s, "</tool_call>", 12);
    if (!frame->opened && !opening) {
        if (!closing) return 0;
        frame->stray = 1;
        return 1;
    }
    frame->opened = 1;
    if (opening) {
        if (frame->inside) note_framing(frame);
        frame->inside = 1;
        frame->text.n = 0;
    } else if (closing) {
        if (!frame->inside) {
            note_framing(frame);
            return 1;
        }
        frame->inside = 0;
        if (frame->closed <= QWEN_MAX_CALLS) {
            frame->lengths[frame->closed] = frame->text.n;
            buf_put(&frame->bodies, frame->text.p, frame->text.n);
        }
        frame->closed++;
    } else if (is_control) {
        frame->nonblank = 1;
        note_framing(frame);
    } else if (frame->inside) {
        buf_put(&frame->text, s, n);
        if (!blank(s, n)) frame->nonblank = 1;
    } else if (!blank(s, n)) {
        frame->nonblank = 1;
        note_framing(frame);
    }
    return 1;
}

int qwen_frame_made_call(const QwenFrame* frame) {
    return frame->stray || (frame->opened && frame->nonblank);
}

static void trim(const char** s, size_t* n) {
    while (*n && isspace((unsigned char)**s)) {
        (*s)++;
        (*n)--;
    }
    while (*n && isspace((unsigned char)(*s)[*n - 1])) (*n)--;
}

static const char* find(const char* s, size_t n, const char* needle) {
    size_t m = strlen(needle);
    for (size_t i = 0; i + m <= n; i++)
        if (!memcmp(s + i, needle, m)) return s + i;
    return NULL;
}

/* The kinds of JSON values a "type" allows: a bit for each of the seven, and whether any name came. */
enum { K_NULL = 1, K_BOOL = 2, K_INTEGER = 4, K_NUMBER = 8, K_STRING = 16, K_ARRAY = 32, K_OBJECT = 64 };

static int has_duplicate_keys(const JVal* value) {
    if (!value || (value->type != J_OBJ && value->type != J_ARR)) return 0;
    for (size_t i = 0; i < value->count; i++) {
        if (value->type == J_OBJ)
            for (size_t j = 0; j < i; j++)
                if (!strcmp(value->keys[i], value->keys[j])) return 1;
        if (has_duplicate_keys(value->items[i])) return 1;
    }
    return 0;
}

static int argument_kind(const JVal* value) {
    switch (value->type) {
        case J_NULL: return K_NULL;
        case J_BOOL: return K_BOOL;
        case J_STR: return K_STRING;
        case J_ARR: return K_ARRAY;
        case J_OBJ: return K_OBJECT;
        case J_NUM:
            return isfinite(value->num) && value->num == floor(value->num)
                ? K_INTEGER | K_NUMBER : K_NUMBER;
        default: return 0;
    }
}

static int boolean_word(const char* text, size_t n, int* value) {
    while (n && isspace((unsigned char)*text)) {
        text++;
        n--;
    }
    while (n && isspace((unsigned char)text[n - 1])) n--;
    if (n == 4 && (text[0] == 't' || text[0] == 'T') &&
        (text[1] == 'r' || text[1] == 'R') &&
        (text[2] == 'u' || text[2] == 'U') &&
        (text[3] == 'e' || text[3] == 'E')) {
        *value = 1;
        return 1;
    }
    if (n == 5 && (text[0] == 'f' || text[0] == 'F') &&
        (text[1] == 'a' || text[1] == 'A') &&
        (text[2] == 'l' || text[2] == 'L') &&
        (text[3] == 's' || text[3] == 'S') &&
        (text[4] == 'e' || text[4] == 'E')) {
        *value = 0;
        return 1;
    }
    return 0;
}

/* Appends the parameter's value to `out` as JSON; 0 when it does not fit the schema. */
int tool_put_argument(Buf* out, const char* text, size_t n, const JVal* schema) {
    int kinds = 0, names = 0, only_string = 0;
    const JVal* type = schema ? json_get(schema, "type") : NULL;
    static const struct { const char* name; int bit; } known[] = {
        {"null", K_NULL}, {"boolean", K_BOOL}, {"integer", K_INTEGER}, {"number", K_NUMBER},
        {"string", K_STRING}, {"array", K_ARRAY}, {"object", K_OBJECT}};
    const JVal* each[16];
    size_t count = 0;
    if (type && type->type == J_STR) {
        each[count++] = type;
    } else if (type && type->type == J_ARR) {
        for (size_t i = 0; i < type->count; i++)
            if (type->items[i]->type == J_STR && count < 16) each[count++] = type->items[i];
    }
    for (size_t i = 0; i < count; i++) {
        names++;
        for (size_t k = 0; k < sizeof known / sizeof known[0]; k++)
            if (!strcmp(each[i]->str, known[k].name)) kinds |= known[k].bit;
    }
    if (names == 1 && kinds == K_STRING) only_string = 1;
    if (!names || only_string) {
        json_put_string(out, text, n);
        return 1;
    }
    int boolean = 0;
    if ((kinds & K_BOOL) && boolean_word(text, n, &boolean)) {
        buf_puts(out, boolean ? "true" : "false");
        return 1;
    }
    const char* start = text;
    size_t length = n;
    trim(&start, &length);
    JVal* value = json_parse(start, length);
    int fits = 0;
    if (value && !has_duplicate_keys(value)) {
        int mask = argument_kind(value);
        if (mask & kinds) {
            json_put_value_spaced(out, value);
            fits = 1;
        } else if (value->type == J_STR && !(kinds & K_STRING)) {
            if ((kinds & K_BOOL) && boolean_word(value->str, value->len, &boolean)) {
                buf_puts(out, boolean ? "true" : "false");
                fits = 1;
            }
            JVal* unquoted = json_parse(value->str, value->len);
            if (!fits && unquoted && !has_duplicate_keys(unquoted) && (argument_kind(unquoted) & kinds)) {
                json_put_value_spaced(out, unquoted);
                fits = 1;
            }
            json_free(unquoted);
        }
    }
    json_free(value);
    if (fits) return 1;
    if (kinds & K_STRING) {
        json_put_string(out, text, n);
        return 1;
    }
    return 0;
}

/* Prefer the template's line-delimited close; inline close text belongs to the value. */
static const char* parameter_end(const char* body, size_t n) {
    const char* first = find(body, n, "</parameter>");
    const char* at = body;
    size_t left = n;
    while (left >= 12) {
        const char* end = find(at, left, "</parameter>");
        if (!end) break;
        if (end == body || end[-1] == '\n' || end[-1] == '\r') return end;
        left -= (size_t)(end + 12 - at);
        at = end + 12;
    }
    return first;
}

/* The arguments of one call: a JSON object. NULL with `error` set on failure. */
static int put_parameters(Buf* out, const char* body, size_t n, const JVal* schema, const char** error) {
    const JVal* properties = schema ? json_get(schema, "properties") : NULL;
    if (properties && properties->type != J_OBJ) properties = NULL;
    buf_putc(out, '{');
    size_t written = 0;
    char** seen = NULL;
    size_t nseen = 0;
    int ok = 1;
    while (n && isspace((unsigned char)*body)) {
        body++;
        n--;
    }
    while (n && ok) {
        const char* close = memchr(body, '>', n);
        const char* end = parameter_end(body, n);
        if (n < 11 || memcmp(body, "<parameter=", 11) || !close || !end || end < close || close == body + 11) {
            *error = "invalid tool call parameter";
            ok = 0;
            break;
        }
        const char* name = body + 11;
        size_t name_n = (size_t)(close - name);
        for (size_t i = 0; i < name_n; i++)
            if (name[i] == '<' || isspace((unsigned char)name[i])) ok = 0;
        if (!ok) {
            *error = "invalid tool call parameter";
            break;
        }
        for (size_t i = 0; i < nseen; i++)
            if (strlen(seen[i]) == name_n && !memcmp(seen[i], name, name_n)) ok = 0;
        if (!ok) {
            *error = "duplicate tool call parameter";
            break;
        }
        const char* value = close + 1;
        size_t value_n = (size_t)(end - value);
        if (value_n && *value == '\n') {
            value++;
            value_n--;
        }
        if (value_n && value[value_n - 1] == '\n') value_n--;
        char* key = str_dup_n(name, name_n);
        const JVal* entry = NULL;
        if (properties)
            for (size_t i = 0; i < properties->count; i++)
                if (!strcmp(properties->keys[i], key)) entry = properties->items[i];
        if (written++) buf_puts(out, ", ");
        json_put_string(out, name, name_n);
        buf_puts(out, ": ");
        if (!tool_put_argument(out, value, value_n, entry)) {
            static char detail[192];
            snprintf(detail, sizeof detail,
                     "a tool call parameter '%.*s' does not fit its schema",
                     (int)(name_n < 80 ? name_n : 80), name);
            *error = detail;
            ok = 0;
        }
        seen = realloc(seen, (nseen + 1) * sizeof *seen);
        seen[nseen++] = key;
        n -= (size_t)(end + 12 - body);
        body = end + 12;
        while (n && isspace((unsigned char)*body)) {
            body++;
            n--;
        }
    }
    for (size_t i = 0; i < nseen; i++) free(seen[i]);
    free(seen);
    buf_putc(out, '}');
    return ok;
}

void qwen_calls_free(QwenCall* calls, size_t ncalls) {
    for (size_t i = 0; i < ncalls; i++) {
        free(calls[i].name);
        free(calls[i].arguments);
    }
}

int qwen_parse_calls(const QwenFrame* frame, const ClientTool* tools, size_t ntools, size_t max_calls,
                     QwenCall calls[QWEN_MAX_CALLS], size_t* ncalls, char* error, size_t error_n) {
    const char* reason = NULL;
    size_t count = 0, total = 0, offset = 0;
    size_t kept = frame->closed < max_calls + 1 ? frame->closed : max_calls + 1;
    *ncalls = 0;
    if (!frame->opened) reason = "invalid MCP tool-call framing";
    for (size_t i = 0; !reason && i < kept; i++) {
        if (frame->framing && i >= frame->framing_at) break;
        const char* body = frame->bodies.p + offset;
        size_t body_n = frame->lengths[i];
        offset += body_n;
        trim(&body, &body_n);
        total += body_n;
        if (total > QWEN_MAX_CALL_BYTES) {
            reason = ntools && tools[0].client_owned
                ? "client tool call exceeds size limit" : "MCP tool call exceeds size limit";
            break;
        }
        if (body_n < 21 || memcmp(body, "<function=", 10) || memcmp(body + body_n - 11, "</function>", 11)) {
            reason = "invalid MCP tool-call framing";
            break;
        }
        const char* close = memchr(body, '>', body_n);
        const char* name = body + 10;
        size_t name_n = (size_t)(close - name);
        const ClientTool* tool = NULL;
        for (size_t k = 0; k < ntools; k++)
            if (tools[k].name_n == name_n && !memcmp(tools[k].name, name, name_n)) tool = &tools[k];
        if (!tool) {
            reason = "unsupported tool name";
            break;
        }
        JVal* declared = json_parse(tool->schema_json, tool->schema_n);
        const JVal* function = declared ? json_get(declared, "function") : NULL;
        const JVal* parameters = function ? json_get(function, "parameters") : NULL;
        const char* rest = close + 1;
        const char* tail = body + body_n - 11;
        size_t rest_n = rest < tail ? (size_t)(tail - rest) : 0;
        Buf arguments = {0};
        int ok = put_parameters(&arguments, rest, rest_n, parameters, &reason);
        json_free(declared);
        if (!ok) {
            buf_free(&arguments);
            break;
        }
        if (count == max_calls) {
            buf_free(&arguments);
            reason = "too many tool calls in one reply";
            break;
        }
        calls[count].name = str_dup_n(tool->name, tool->name_n);
        calls[count].name_n = tool->name_n;
        calls[count].arguments = arguments.p;
        calls[count].arguments_n = arguments.n;
        count++;
    }
    if (!reason && (frame->framing || frame->inside || !count)) reason = "invalid MCP tool-call framing";
    if (reason) {
        qwen_calls_free(calls, count);
        snprintf(error, error_n, "%s", reason);
        return 0;
    }
    *ncalls = count;
    return 1;
}

int qwen_result_text(const char* helper_result, size_t helper_result_n, Buf* text, size_t limit) {
    JVal* answer = json_parse(helper_result, helper_result_n);
    const JVal* result = answer ? json_get(answer, "result") : NULL;
    if (!result) result = answer;
    const JVal* content = result ? json_get(result, "content") : NULL;
    const JVal* failed = result ? json_get(result, "isError") : NULL;
    int plain = content && content->type == J_ARR && content->count && !(failed && failed->type == J_BOOL && failed->boolean);
    for (size_t i = 0; plain && i < content->count; i++) {
        const JVal* kind = json_get(content->items[i], "type");
        const JVal* words = json_get(content->items[i], "text");
        plain = kind && kind->type == J_STR && !strcmp(kind->str, "text") && words && words->type == J_STR;
    }
    if (plain) {
        for (size_t i = 0; i < content->count; i++) {
            const JVal* words = json_get(content->items[i], "text");
            if (i) buf_putc(text, '\n');
            buf_put(text, words->str, words->len);
        }
    } else if (result) {
        json_put_value_spaced(text, result);
    } else {
        buf_put(text, helper_result, helper_result_n);
    }
    json_free(answer);
    return text->n <= limit;
}
