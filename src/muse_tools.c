#include "muse_tools.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

static void trim(const char** text, size_t* n) {
    while (*n && isspace((unsigned char)**text)) {
        (*text)++;
        (*n)--;
    }
    while (*n && isspace((unsigned char)(*text)[*n - 1])) (*n)--;
}

static const char* find_text(const char* text, size_t n, const char* needle) {
    size_t needle_n = strlen(needle);
    for (size_t i = 0; i + needle_n <= n; i++)
        if (!memcmp(text + i, needle, needle_n)) return text + i;
    return NULL;
}

static int attr_decode(const char* text, size_t n, Buf* out) {
    static const struct {
        const char* entity;
        char value;
    } known[] = {
        {"&quot;", '"'}, {"&#39;", '\''}, {"&amp;", '&'},
        {"&lt;", '<'}, {"&gt;", '>'},
    };
    for (size_t i = 0; i < n;) {
        if (text[i] != '&') {
            buf_putc(out, (unsigned char)text[i++]);
            continue;
        }
        int found = 0;
        for (size_t k = 0; k < sizeof known / sizeof *known; k++) {
            size_t length = strlen(known[k].entity);
            if (i + length <= n && !memcmp(text + i, known[k].entity, length)) {
                buf_putc(out, known[k].value);
                i += length;
                found = 1;
                break;
            }
        }
        if (!found) return 0;
    }
    return 1;
}

static const char* parameter_end(const char* body, size_t n) {
    static const char marker[] = "</atem:parameter>";
    size_t marker_n = sizeof marker - 1;
    const char* first = find_text(body, n, marker);
    const char* at = body;
    size_t left = n;
    while (left >= marker_n) {
        const char* end = find_text(at, left, marker);
        if (!end) break;
        const char* after = end + marker_n;
        if (after == body + n || isspace((unsigned char)*after) ||
            ((size_t)(body + n - after) >= sizeof "</atem:invoke>" - 1 &&
             !memcmp(after, "</atem:invoke>", sizeof "</atem:invoke>" - 1)))
            return end;
        left = (size_t)(body + n - after);
        at = after;
    }
    return first;
}

static int seen_name(char** seen, size_t count, const char* name, size_t name_n) {
    for (size_t i = 0; i < count; i++)
        if (strlen(seen[i]) == name_n && !memcmp(seen[i], name, name_n)) return 1;
    return 0;
}

static int validate_arguments(const char** error, char** seen, size_t nseen, const JVal* schema) {
    if (!schema || schema->type != J_OBJ) return 1;
    const JVal* required = json_get(schema, "required");
    if (required && required->type == J_ARR) {
        for (size_t i = 0; i < required->count; i++) {
            const JVal* name = required->items[i];
            if (name->type == J_STR &&
                !seen_name(seen, nseen, name->str, name->len)) {
                *error = "a required Muse tool call parameter is missing";
                return 0;
            }
        }
    }
    return 1;
}

static int put_parameters(Buf* arguments, const char* body, size_t n, const JVal* schema,
                          const char** rest, const char** error) {
    static const char prefix[] = "<atem:parameter name=\"";
    static const char suffix[] = "</atem:parameter>";
    const JVal* properties = schema ? json_get(schema, "properties") : NULL;
    if (properties && properties->type != J_OBJ) properties = NULL;
    char** seen = NULL;
    size_t nseen = 0;
    int ok = 1;
    buf_putc(arguments, '{');
    while (n && isspace((unsigned char)*body)) {
        body++;
        n--;
    }
    while (n >= sizeof "</atem:invoke>" - 1 &&
           memcmp(body, "</atem:invoke>", sizeof "</atem:invoke>" - 1)) {
        if (n < sizeof prefix - 1 || memcmp(body, prefix, sizeof prefix - 1)) {
            *error = "invalid Muse tool call parameter";
            ok = 0;
            break;
        }
        const char* name = body + sizeof prefix - 1;
        const char* close = find_text(name, n - (sizeof prefix - 1), "\">");
        const char* end = parameter_end(body, n);
        if (!close || !end || end < close) {
            *error = "invalid Muse tool call parameter";
            ok = 0;
            break;
        }
        Buf decoded = {0};
        if (!attr_decode(name, (size_t)(close - name), &decoded) || !decoded.n ||
            seen_name(seen, nseen, decoded.p, decoded.n)) {
            *error = "invalid or duplicate Muse tool call parameter";
            buf_free(&decoded);
            ok = 0;
            break;
        }
        const JVal* additional = schema ? json_get(schema, "additionalProperties") : NULL;
        if (!additional || (additional->type == J_BOOL && !additional->boolean)) {
            int found = 0;
            if (properties)
                for (size_t i = 0; i < properties->count; i++)
                    if (properties->key_lens[i] == decoded.n &&
                        !memcmp(properties->keys[i], decoded.p, decoded.n)) found = 1;
            if (!found) {
                *error = "unsupported tool call parameter";
                buf_free(&decoded);
                ok = 0;
                break;
            }
        }
        const char* value = close + 2;
        size_t value_n = (size_t)(end - value);
        if (value_n && value[0] == '\n') {
            value++;
            value_n--;
        }
        if (value_n && value[value_n - 1] == '\n') value_n--;
        const JVal* entry = NULL;
        if (properties) {
            for (size_t i = 0; i < properties->count; i++)
                if (properties->key_lens[i] == decoded.n &&
                    !memcmp(properties->keys[i], decoded.p, decoded.n)) {
                    entry = properties->items[i];
                    break;
                }
        }
        if (nseen) buf_puts(arguments, ",");
        json_put_string(arguments, decoded.p, decoded.n);
        buf_putc(arguments, ':');
        if (!tool_put_argument(arguments, value, value_n, entry)) {
            *error = "a Muse tool call parameter does not fit its schema";
            buf_free(&decoded);
            ok = 0;
            break;
        }
        seen = realloc(seen, (nseen + 1) * sizeof *seen);
        seen[nseen++] = str_dup_n(decoded.p, decoded.n);
        buf_free(&decoded);
        n -= (size_t)(end + sizeof suffix - 1 - body);
        body = end + sizeof suffix - 1;
        while (n && isspace((unsigned char)*body)) {
            body++;
            n--;
        }
    }
    if (n < sizeof "</atem:invoke>" - 1) {
        *error = "invalid Muse tool-call framing";
        ok = 0;
    }
    if (ok) ok = validate_arguments(error, seen, nseen, schema);
    for (size_t i = 0; i < nseen; i++) free(seen[i]);
    free(seen);
    if (!ok) return 0;
    buf_putc(arguments, '}');
    *rest = body;
    return 1;
}

int muse_parse_calls(const QwenFrame* frame, const ClientTool* tools, size_t ntools, size_t max_calls,
                     QwenCall calls[QWEN_MAX_CALLS], size_t* ncalls, char* error, size_t error_n) {
    static const char wrapper_open[] = "<atem:function_calls>";
    static const char wrapper_close[] = "</atem:function_calls>";
    static const char invoke_open[] = "<atem:invoke name=\"";
    static const char invoke_close[] = "</atem:invoke>";
    const char* reason = NULL;
    size_t count = 0, total = 0, offset = 0;
    size_t kept = frame->closed < max_calls + 1 ? frame->closed : max_calls + 1;
    *ncalls = 0;
    if (!frame->opened) reason = "invalid Muse tool-call framing";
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
        if (body_n < sizeof wrapper_open - 1 + sizeof wrapper_close - 1 ||
            memcmp(body, wrapper_open, sizeof wrapper_open - 1) ||
            memcmp(body + body_n - (sizeof wrapper_close - 1), wrapper_close,
                   sizeof wrapper_close - 1)) {
            reason = "invalid Muse tool-call framing";
            break;
        }
        const char* inner = body + sizeof wrapper_open - 1;
        size_t inner_n = body_n - (sizeof wrapper_open - 1) - (sizeof wrapper_close - 1);
        trim(&inner, &inner_n);
        if (inner_n < sizeof invoke_open - 1 ||
            memcmp(inner, invoke_open, sizeof invoke_open - 1)) {
            reason = "invalid Muse tool-call framing";
            break;
        }
        const char* encoded = inner + sizeof invoke_open - 1;
        const char* close = find_text(encoded, (size_t)(inner + inner_n - encoded), "\">");
        if (!close) {
            reason = "invalid Muse tool-call framing";
            break;
        }
        Buf name = {0};
        if (!attr_decode(encoded, (size_t)(close - encoded), &name) || !name.n) {
            buf_free(&name);
            reason = "invalid Muse tool-call framing";
            break;
        }
        const ClientTool* tool = NULL;
        for (size_t k = 0; k < ntools; k++)
            if (tools[k].name_n == name.n && !memcmp(tools[k].name, name.p, name.n)) tool = &tools[k];
        if (!tool) {
            buf_free(&name);
            reason = "unsupported tool name";
            break;
        }
        JVal* declared = json_parse(tool->schema_json, tool->schema_n);
        const JVal* function = declared ? json_get(declared, "function") : NULL;
        const JVal* parameters = function ? json_get(function, "parameters") : NULL;
        const char* rest = NULL;
        Buf arguments = {0};
        int ok = put_parameters(&arguments, close + 2,
                                (size_t)(inner + inner_n - (close + 2)),
                                parameters, &rest, &reason);
        if (ok) {
            size_t left = rest ? (size_t)(inner + inner_n - rest) : 0;
            trim(&rest, &left);
            if (left != sizeof invoke_close - 1 ||
                memcmp(rest, invoke_close, sizeof invoke_close - 1))
                ok = 0, reason = "Muse permits one tool invocation per message";
        }
        json_free(declared);
        if (!ok) {
            buf_free(&arguments);
            buf_free(&name);
            break;
        }
        if (count == max_calls) {
            buf_free(&arguments);
            buf_free(&name);
            reason = "too many tool calls in one reply";
            break;
        }
        calls[count].name = name.p;
        calls[count].name_n = name.n;
        calls[count].arguments = arguments.p;
        calls[count].arguments_n = arguments.n;
        count++;
    }
    if (!reason && (frame->framing || frame->inside || !count))
        reason = "invalid Muse tool-call framing";
    if (reason) {
        qwen_calls_free(calls, count);
        snprintf(error, error_n, "%s", reason);
        return 0;
    }
    *ncalls = count;
    return 1;
}
