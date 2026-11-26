#include "schema.h"

#include <math.h>
#include <regex.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DEPTH 48
#define MAX_UNIQUE_ITEMS 4096

typedef struct {
    const JVal* root;
    char* err;
    size_t errlen;
    int unsupported;
} Ctx;

static int fail(Ctx* c, const char* path, const char* fmt, ...) __attribute__((format(printf, 3, 4)));

static int fail(Ctx* c, const char* path, const char* fmt, ...) {
    char message[200];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(message, sizeof message, fmt, ap);
    va_end(ap);
    snprintf(c->err, c->errlen, "%s: %s", *path ? path : "$", message);
    return -1;
}

static int unsupported(Ctx* c, const char* keyword) {
    snprintf(c->err, c->errlen, "unsupported schema keyword: %s", keyword);
    c->unsupported = 1;
    return -1;
}

/* Keywords that restrict values and that this validator does not implement. */
static const char* const UNSUPPORTED[] = {
    "contains", "minContains", "maxContains", "if", "then", "else",
    "dependentRequired", "dependentSchemas", "dependencies", "propertyNames",
    "patternProperties", "unevaluatedItems", "unevaluatedProperties",
    "$dynamicRef", "$recursiveRef", "contentEncoding", "contentMediaType",
    "contentSchema", NULL,
};

/* Reports an unusable schema found while evaluating an alternative. */
static int adopt(Ctx* c, const char* message) {
    snprintf(c->err, c->errlen, "%s", message);
    c->unsupported = 1;
    return -1;
}

static int equal(const JVal* a, const JVal* b) {
    if (a->type != b->type) return 0;
    switch (a->type) {
        case J_NULL: return 1;
        case J_BOOL: return !!a->boolean == !!b->boolean;
        case J_NUM: return a->num == b->num;
        case J_STR: return a->len == b->len && !memcmp(a->str, b->str, a->len);
        case J_ARR:
            if (a->count != b->count) return 0;
            for (size_t i = 0; i < a->count; i++)
                if (!equal(a->items[i], b->items[i])) return 0;
            return 1;
        case J_OBJ:
            if (a->count != b->count) return 0;
            for (size_t i = 0; i < a->count; i++) {
                const JVal* other = json_get(b, a->keys[i]);
                if (!other || !equal(a->items[i], other)) return 0;
            }
            return 1;
    }
    return 0;
}

static int is_integer(const JVal* v) {
    return v->type == J_NUM && isfinite(v->num) && v->num == floor(v->num);
}

static int type_matches(const char* type, const JVal* v) {
    if (!strcmp(type, "null")) return v->type == J_NULL;
    if (!strcmp(type, "boolean")) return v->type == J_BOOL;
    if (!strcmp(type, "object")) return v->type == J_OBJ;
    if (!strcmp(type, "array")) return v->type == J_ARR;
    if (!strcmp(type, "string")) return v->type == J_STR;
    if (!strcmp(type, "number")) return v->type == J_NUM;
    if (!strcmp(type, "integer")) return is_integer(v);
    return -1;
}

static size_t code_points(const JVal* s) {
    size_t count = 0;
    for (size_t i = 0; i < s->len; i++)
        if (((unsigned char)s->str[i] & 0xC0) != 0x80) count++;
    return count;
}

static const JVal* resolve(Ctx* c, const char* ref) {
    if (ref[0] != '#') return NULL;
    const JVal* node = c->root;
    const char* p = ref + 1;
    if (*p == '\0') return node;
    if (*p != '/') return NULL;
    while (*p) {
        p++;
        char token[256];
        size_t n = 0;
        while (*p && *p != '/') {
            if (n + 1 >= sizeof token) return NULL;
            if (*p == '~' && p[1] == '0') { token[n++] = '~'; p += 2; }
            else if (*p == '~' && p[1] == '1') { token[n++] = '/'; p += 2; }
            else if (*p == '%') return NULL;
            else token[n++] = *p++;
        }
        token[n] = '\0';
        if (node->type == J_OBJ) {
            node = json_get(node, token);
        } else if (node->type == J_ARR) {
            char* end;
            unsigned long index = strtoul(token, &end, 10);
            if (!*token || *end || index >= node->count) return NULL;
            node = node->items[index];
        } else {
            return NULL;
        }
        if (!node) return NULL;
    }
    return node;
}

static int check(Ctx* c, const JVal* schema, const JVal* v, const char* path, int depth);

static int check_pattern(Ctx* c, const JVal* v, const char* pattern, const char* path) {
    regex_t re;
    int flags = REG_EXTENDED | REG_NOSUB;
#ifdef REG_ENHANCED
    flags |= REG_ENHANCED;
#endif
    if (regcomp(&re, pattern, flags) != 0) {
        c->unsupported = 1;
        snprintf(c->err, c->errlen, "unsupported schema pattern");
        return -1;
    }
    int matched = regexec(&re, v->str, 0, NULL, 0) == 0;
    regfree(&re);
    return matched ? 0 : fail(c, path, "string does not match the required pattern");
}

static int check_number(Ctx* c, const JVal* schema, const JVal* v, const char* path) {
    const JVal* limit;
    if ((limit = json_get(schema, "minimum")) && limit->type == J_NUM && v->num < limit->num)
        return fail(c, path, "%g is less than the minimum of %g", v->num, limit->num);
    if ((limit = json_get(schema, "maximum")) && limit->type == J_NUM && v->num > limit->num)
        return fail(c, path, "%g is greater than the maximum of %g", v->num, limit->num);
    if ((limit = json_get(schema, "exclusiveMinimum")) && limit->type == J_NUM &&
        v->num <= limit->num)
        return fail(c, path, "%g is not greater than %g", v->num, limit->num);
    if ((limit = json_get(schema, "exclusiveMaximum")) && limit->type == J_NUM &&
        v->num >= limit->num)
        return fail(c, path, "%g is not less than %g", v->num, limit->num);
    if ((limit = json_get(schema, "multipleOf")) && limit->type == J_NUM && limit->num > 0) {
        double quotient = v->num / limit->num;
        if (fabs(quotient - round(quotient)) > 1e-9)
            return fail(c, path, "%g is not a multiple of %g", v->num, limit->num);
    }
    return 0;
}

static int check_string(Ctx* c, const JVal* schema, const JVal* v, const char* path) {
    const JVal* limit;
    size_t length = code_points(v);
    if ((limit = json_get(schema, "minLength")) && limit->type == J_NUM &&
        (double)length < limit->num)
        return fail(c, path, "string is shorter than %g characters", limit->num);
    if ((limit = json_get(schema, "maxLength")) && limit->type == J_NUM &&
        (double)length > limit->num)
        return fail(c, path, "string is longer than %g characters", limit->num);
    const char* pattern = json_str(json_get(schema, "pattern"));
    if (pattern) return check_pattern(c, v, pattern, path);
    return 0;
}

static int check_array(Ctx* c, const JVal* schema, const JVal* v, const char* path,
                       int depth) {
    const JVal* limit;
    if ((limit = json_get(schema, "minItems")) && limit->type == J_NUM &&
        (double)v->count < limit->num)
        return fail(c, path, "array has fewer than %g items", limit->num);
    if ((limit = json_get(schema, "maxItems")) && limit->type == J_NUM &&
        (double)v->count > limit->num)
        return fail(c, path, "array has more than %g items", limit->num);
    const JVal* unique = json_get(schema, "uniqueItems");
    if (unique && unique->type == J_BOOL && unique->boolean) {
        if (v->count > MAX_UNIQUE_ITEMS) return unsupported(c, "uniqueItems on a large array");
        for (size_t i = 0; i < v->count; i++)
            for (size_t j = i + 1; j < v->count; j++)
                if (equal(v->items[i], v->items[j]))
                    return fail(c, path, "array items are not unique");
    }
    const JVal* prefix = json_get(schema, "prefixItems");
    size_t start = 0;
    if (prefix) {
        if (prefix->type != J_ARR) return unsupported(c, "prefixItems");
        for (size_t i = 0; i < prefix->count && i < v->count; i++) {
            char child[300];
            snprintf(child, sizeof child, "%s[%zu]", path, i);
            if (check(c, prefix->items[i], v->items[i], child, depth + 1) != 0) return -1;
        }
        start = prefix->count;
    }
    const JVal* items = json_get(schema, "items");
    if (items) {
        if (items->type == J_ARR) return unsupported(c, "items (array form)");
        for (size_t i = start; i < v->count; i++) {
            char child[300];
            snprintf(child, sizeof child, "%s[%zu]", path, i);
            if (check(c, items, v->items[i], child, depth + 1) != 0) return -1;
        }
    }
    return 0;
}

static int check_object(Ctx* c, const JVal* schema, const JVal* v, const char* path,
                        int depth) {
    const JVal* limit;
    if ((limit = json_get(schema, "minProperties")) && limit->type == J_NUM &&
        (double)v->count < limit->num)
        return fail(c, path, "object has fewer than %g properties", limit->num);
    if ((limit = json_get(schema, "maxProperties")) && limit->type == J_NUM &&
        (double)v->count > limit->num)
        return fail(c, path, "object has more than %g properties", limit->num);
    const JVal* required = json_get(schema, "required");
    if (required && required->type == J_ARR) {
        for (size_t i = 0; i < required->count; i++) {
            const char* name = json_str(required->items[i]);
            if (name && !json_get(v, name))
                return fail(c, path, "'%s' is a required property", name);
        }
    }
    const JVal* properties = json_get(schema, "properties");
    const JVal* additional = json_get(schema, "additionalProperties");
    for (size_t i = 0; i < v->count; i++) {
        const JVal* declared = properties && properties->type == J_OBJ
            ? json_get(properties, v->keys[i]) : NULL;
        char child[300];
        snprintf(child, sizeof child, "%s.%s", path, v->keys[i]);
        if (declared) {
            if (check(c, declared, v->items[i], child, depth + 1) != 0) return -1;
        } else if (additional) {
            if (additional->type == J_BOOL) {
                if (!additional->boolean)
                    return fail(c, path, "additional property '%s' is not allowed", v->keys[i]);
            } else if (check(c, additional, v->items[i], child, depth + 1) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int check(Ctx* c, const JVal* schema, const JVal* v, const char* path, int depth) {
    if (depth > MAX_DEPTH) return unsupported(c, "recursion depth");
    if (schema->type == J_BOOL) {
        return schema->boolean ? 0 : fail(c, path, "no value is allowed here");
    }
    if (schema->type != J_OBJ) {
        snprintf(c->err, c->errlen, "a schema must be an object or a boolean");
        c->unsupported = 1;
        return -1;
    }
    for (size_t i = 0; UNSUPPORTED[i]; i++)
        if (json_get(schema, UNSUPPORTED[i])) return unsupported(c, UNSUPPORTED[i]);

    const JVal* ref = json_get(schema, "$ref");
    if (ref) {
        const char* target = json_str(ref);
        const JVal* resolved = target ? resolve(c, target) : NULL;
        if (!resolved) {
            snprintf(c->err, c->errlen, "unresolvable $ref");
            c->unsupported = 1;
            return -1;
        }
        if (check(c, resolved, v, path, depth + 1) != 0) return -1;
    }

    const JVal* type = json_get(schema, "type");
    if (type) {
        int ok = 0;
        if (type->type == J_STR) {
            int result = type_matches(type->str, v);
            if (result < 0) return unsupported(c, "type");
            ok = result;
        } else if (type->type == J_ARR) {
            for (size_t i = 0; i < type->count; i++) {
                const char* name = json_str(type->items[i]);
                int result = name ? type_matches(name, v) : -1;
                if (result < 0) return unsupported(c, "type");
                if (result) ok = 1;
            }
        } else {
            return unsupported(c, "type");
        }
        if (!ok) return fail(c, path, "value has the wrong type");
    }

    const JVal* constant = json_get(schema, "const");
    if (constant && !equal(constant, v)) return fail(c, path, "value does not equal the constant");
    const JVal* enumeration = json_get(schema, "enum");
    if (enumeration) {
        if (enumeration->type != J_ARR) return unsupported(c, "enum");
        int found = 0;
        for (size_t i = 0; i < enumeration->count && !found; i++)
            found = equal(enumeration->items[i], v);
        if (!found) return fail(c, path, "value is not one of the allowed values");
    }

    if (v->type == J_NUM && check_number(c, schema, v, path) != 0) return -1;
    if (v->type == J_STR && check_string(c, schema, v, path) != 0) return -1;
    if (v->type == J_ARR && check_array(c, schema, v, path, depth) != 0) return -1;
    if (v->type == J_OBJ && check_object(c, schema, v, path, depth) != 0) return -1;

    const JVal* all = json_get(schema, "allOf");
    if (all) {
        if (all->type != J_ARR) return unsupported(c, "allOf");
        for (size_t i = 0; i < all->count; i++)
            if (check(c, all->items[i], v, path, depth + 1) != 0) return -1;
    }
    const JVal* any = json_get(schema, "anyOf");
    if (any) {
        if (any->type != J_ARR || !any->count) return unsupported(c, "anyOf");
        int matched = 0;
        for (size_t i = 0; i < any->count && !matched; i++) {
            char scratch[200];
            Ctx branch = {c->root, scratch, sizeof scratch, 0};
            if (check(&branch, any->items[i], v, path, depth + 1) == 0) matched = 1;
            else if (branch.unsupported) return adopt(c, scratch);
        }
        if (!matched) return fail(c, path, "value does not match any allowed schema");
    }
    const JVal* one = json_get(schema, "oneOf");
    if (one) {
        if (one->type != J_ARR || !one->count) return unsupported(c, "oneOf");
        int matches = 0;
        for (size_t i = 0; i < one->count; i++) {
            char scratch[200];
            Ctx branch = {c->root, scratch, sizeof scratch, 0};
            if (check(&branch, one->items[i], v, path, depth + 1) == 0) matches++;
            else if (branch.unsupported) return adopt(c, scratch);
        }
        if (matches != 1) return fail(c, path, "value must match exactly one allowed schema");
    }
    const JVal* negated = json_get(schema, "not");
    if (negated) {
        char scratch[200];
        Ctx branch = {c->root, scratch, sizeof scratch, 0};
        int result = check(&branch, negated, v, path, depth + 1);
        if (branch.unsupported) return adopt(c, scratch);
        if (result == 0) return fail(c, path, "value matches a disallowed schema");
    }
    return 0;
}

int schema_validate(const JVal* schema, const JVal* instance, char* err, size_t errlen) {
    Ctx c = {schema, err, errlen, 0};
    if (errlen) err[0] = '\0';
    if (!schema || !instance) {
        snprintf(err, errlen, "missing schema or instance");
        return -2;
    }
    if (schema->type == J_OBJ) {
        const char* dialect = json_str(json_get(schema, "$schema"));
        if (dialect && !strstr(dialect, "json-schema.org/draft/2020-12") &&
            !strstr(dialect, "json-schema.org/draft/2019-09") &&
            !strstr(dialect, "json-schema.org/draft-07")) {
            snprintf(err, errlen, "unsupported tool input schema dialect");
            return -2;
        }
    }
    int result = check(&c, schema, instance, "", 0);
    if (result == 0) return 0;
    return c.unsupported ? -2 : -1;
}
