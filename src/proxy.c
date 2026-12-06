#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <CommonCrypto/CommonDigest.h>

#include "buf.h"
#include "json.h"

#define MAX_REQUEST_BYTES (32u << 20)
#define MAX_HEADER_BYTES (64u << 10)
#define MAX_FRAME_BYTES (32u << 20)
#define SESSION_ID_LEN 16

typedef struct Known {
    char key[65], conversation[SESSION_ID_LEN + 1];
    int messages;
    struct Known* next;
} Known;

typedef struct {
    int enabled;
    int persist;
    char path[PATH_MAX];
    size_t limit;
    Known* known;
    char opened[SESSION_ID_LEN + 1];
    int attempts;
    char running[64][SESSION_ID_LEN + 1];
    size_t n_running;
    int warned;
} Mapping;

typedef struct {
    char socket_path[sizeof(((struct sockaddr_un*)0)->sun_path)];
    char host[256];
    int port;
    char* auth_token_env;
    char** allowed_origins;
    size_t n_origins;
    char* config_default_model;
    pthread_mutex_t lock;
    char* default_model;
    int workers;
    pthread_cond_t workers_done;
    Mapping mapping;
    int reasoning_field;
} Proxy;

typedef struct {
    int fd;
    Proxy* proxy;
} Client;

static volatile sig_atomic_t stopping;
static int listener_global = -1;

static void usage(const char* program) {
    fprintf(stderr,
            "usage: %s [--socket PATH] [--host ADDR] [--port N] [--config FILE]\n"
            "          [--auth-token-env VAR] [--allowed-origin ORIGIN]\n"
            "          [--stateless managed|unmanaged] [--state FILE|off]\n"
            "          [--reasoning think|field]\n"
            "\nThe C proxy supports explicit moirai_session_id requests, stateless\n"
            "managed transcript mapping, and stateless unmanaged requests.\n", program);
}

static int streq(const JVal* value, const char* wanted) {
    return value && value->type == J_STR && !strcmp(value->str, wanted);
}

static int valid_session(const char* value);
static int valid_hex_key(const char* value, size_t n) {
    if (n != 64) return 0;
    for (size_t i = 0; i < n; i++)
        if (!(value[i] >= '0' && value[i] <= '9') &&
            !(value[i] >= 'a' && value[i] <= 'f')) return 0;
    return 1;
}
static JVal* native_unary(Proxy* proxy, const char* request);

static int write_all(int fd, const char* data, size_t n) {
    while (n) {
        ssize_t wrote = write(fd, data, n);
        if (wrote < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (!wrote) return -1;
        data += wrote;
        n -= (size_t)wrote;
    }
    return 0;
}

static ssize_t read_retry(int fd, void* out, size_t n) {
    for (;;) {
        ssize_t got = read(fd, out, n);
        if (got < 0 && errno == EINTR) continue;
        return got;
    }
}

static int read_exact(int fd, char* out, size_t n) {
    while (n) {
        ssize_t got = read_retry(fd, out, n);
        if (got < 0) return -1;
        if (!got) return -1;
        out += got;
        n -= (size_t)got;
    }
    return 0;
}

static char* read_file(const char* path, size_t* size) {
    FILE* file = fopen(path, "rb");
    if (!file) return NULL;
    if (fseek(file, 0, SEEK_END)) {
        fclose(file);
        return NULL;
    }

    long end = ftell(file);
    if (end < 0 || fseek(file, 0, SEEK_SET)) {
        fclose(file);
        return NULL;
    }
    char* data = malloc((size_t)end + 1);
    if (!data) {
        fclose(file);
        return NULL;
    }
    size_t got = fread(data, 1, (size_t)end, file);
    fclose(file);
    if (got != (size_t)end) {
        free(data);
        return NULL;
    }
    data[got] = 0;
    *size = got;
    return data;
}

static void mapping_free(Proxy* proxy) {
    Known* item = proxy->mapping.known;
    while (item) {
        Known* next = item->next;
        free(item);
        item = next;
    }
    proxy->mapping.known = NULL;
}

static int mapping_save_locked(Proxy* proxy) {
    Mapping* mapping = &proxy->mapping;
    if (!mapping->enabled || !mapping->persist || !mapping->path[0]) return 0;
    Buf state = {0};
    buf_puts(&state, "{\"version\":1,\"opened\":");
    if (mapping->opened[0]) json_put_str(&state, mapping->opened);
    else buf_puts(&state, "null");
    buf_puts(&state, ",\"known\":[");
    int comma = 0;
    for (Known* item = mapping->known; item; item = item->next) {
        if (comma) buf_putc(&state, ',');
        buf_putc(&state, '[');
        json_put_str(&state, item->key);
        buf_putc(&state, ',');
        json_put_str(&state, item->conversation);
        buf_printf(&state, ",%d]", item->messages);
        comma = 1;
    }
    buf_puts(&state, "]}");
    char temporary[PATH_MAX];
    snprintf(temporary, sizeof temporary, "%s.%ld.tmp", mapping->path, (long)getpid());
    int fd = open(temporary, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    int ok = fd >= 0 && fchmod(fd, 0600) == 0 &&
        write_all(fd, state.p, state.n) == 0 && fsync(fd) == 0;
    if (fd >= 0 && close(fd)) ok = 0;
    if (ok && rename(temporary, mapping->path)) ok = 0;
    if (!ok) {
        unlink(temporary);
        if (!mapping->warned) {
            fprintf(stderr, "moirai-proxy: cannot keep its state in %s: %s\n",
                    mapping->path, strerror(errno));
            mapping->warned = 1;
        }
    }
    buf_free(&state);
    return ok ? 0 : -1;
}

static void mapping_load(Proxy* proxy) {
    Mapping* mapping = &proxy->mapping;
    if (!mapping->enabled || !mapping->persist || !mapping->path[0]) return;
    size_t n;
    char* text = read_file(mapping->path, &n);
    if (!text) return;
    JVal* state = json_parse(text, n);
    free(text);
    const JVal* version = json_get(state, "version");
    if (!state || !version || version->type != J_NUM || (int)version->num != 1) {
        json_free(state);
        return;
    }
    const JVal* opened = json_get(state, "opened");
    if (opened && opened->type == J_STR && valid_session(opened->str) &&
        strcmp(opened->str, "new"))
        snprintf(mapping->opened, sizeof mapping->opened, "%s", opened->str);
    const JVal* known = json_get(state, "known");
    size_t count = 0;
    for (size_t i = 0; known && known->type == J_ARR && i < known->count; i++) {
        const JVal* row = known->items[i];
        if (!row || row->type != J_ARR || row->count != 3) continue;
        const JVal* key = row->items[0], *conversation = row->items[1], *messages = row->items[2];
        if (!key || key->type != J_STR || !valid_hex_key(key->str, key->len) || !conversation ||
            conversation->type != J_STR || !valid_session(conversation->str) ||
            !strcmp(conversation->str, "new") || !messages || messages->type != J_NUM ||
            messages->num < 0) continue;
        Known* item = calloc(1, sizeof *item);
        if (!item) break;
        memcpy(item->key, key->str, 64);
        snprintf(item->conversation, sizeof item->conversation, "%s", conversation->str);
        item->messages = (int)messages->num;
        Known** tail = &mapping->known;
        while (*tail) tail = &(*tail)->next;
        *tail = item;
        count++;
    }
    while (count > mapping->limit && mapping->known) {
        Known* at = mapping->known;
        while (at->next && at->next->next) at = at->next;
        Known* old = at->next;
        if (!old) {
            mapping->known = NULL;
            free(at);
        } else {
            at->next = NULL;
            free(old);
        }
        count--;
    }
    json_free(state);
}

static void append_json_field(Buf* out, const char* key, const JVal* value) {
    json_put_str(out, key);
    buf_putc(out, ':');
    json_put_value(out, value);
}

static int valid_session(const char* value) {
    if (!strcmp(value, "new")) return 1;
    if (strlen(value) != SESSION_ID_LEN) return 0;
    for (size_t i = 0; i < SESSION_ID_LEN; i++)
        if (!isxdigit((unsigned char)value[i])) return 0;
    return 1;
}

static void sha_add(CC_SHA256_CTX* hash, const void* data, size_t n) {
    CC_SHA256_Update(hash, data, (CC_LONG)n);
}

static char* trim_copy(const char* text, size_t n) {
    const char* marker = NULL;
    size_t marker_n = 0;
    for (size_t i = 0; i + 8 <= n; i++) {
        if (!memcmp(text + i, "</think>", 8)) {
            marker = text + i + 8;
            marker_n = n - i - 8;
        }
    }
    if (marker) {
        text = marker;
        n = marker_n;
    }
    while (n && isspace((unsigned char)*text)) {
        text++;
        n--;
    }
    while (n && isspace((unsigned char)text[n - 1])) n--;
    return str_dup_n(text, n);
}

static void feed_native_message(CC_SHA256_CTX* hash, const JVal* message) {
    Buf canonical = {0};
    const JVal* role = json_get(message, "role");
    const JVal* content = json_get(message, "content");
    buf_putc(&canonical, '[');
    json_put_value(&canonical, role);
    buf_putc(&canonical, ',');
    if (streq(role, "user") && content && content->type == J_ARR) {
        int text_only = 1;
        for (size_t i = 0; i < content->count; i++)
            if (!streq(json_get(content->items[i], "type"), "text")) text_only = 0;
        if (text_only) {
            Buf text = {0};
            for (size_t i = 0; i < content->count; i++) {
                const JVal* piece = json_get(content->items[i], "text");
                buf_put(&text, piece->str, piece->len);
            }

            json_put_string(&canonical, text.p ? text.p : "", text.n);
            buf_free(&text);
        } else {
            json_put_canonical(&canonical, content);
        }
    } else if (streq(role, "assistant")) {
        char* trimmed = trim_copy(content && content->type == J_STR ? content->str : "",
                                  content && content->type == J_STR ? content->len : 0);
        json_put_str(&canonical, trimmed);
        free(trimmed);
        buf_puts(&canonical, ",[");
        const JVal* calls = json_get(message, "tool_calls");
        for (size_t i = 0; calls && calls->type == J_ARR && i < calls->count; i++) {
            if (i) buf_putc(&canonical, ',');
            const JVal* call = calls->items[i];
            buf_putc(&canonical, '[');
            const JVal* id = json_get(call, "id");
            if (id) json_put_value(&canonical, id);
            else buf_puts(&canonical, "null");
            buf_putc(&canonical, ',');
            json_put_value(&canonical, json_get(call, "name"));
            buf_putc(&canonical, ',');
            json_put_canonical(&canonical, json_get(call, "arguments"));
            buf_putc(&canonical, ']');
        }
        buf_putc(&canonical, ']');
    } else if (streq(role, "tool")) {
        json_put_value(&canonical, json_get(message, "call"));
        buf_putc(&canonical, ',');
        json_put_canonical(&canonical, content);
    } else {
        json_put_value(&canonical, content);
    }
    buf_putc(&canonical, ']');
    sha_add(hash, canonical.p, canonical.n);
    sha_add(hash, "\n", 1);
    buf_free(&canonical);
}

static void feed_openai_assistant(CC_SHA256_CTX* hash, const char* content, size_t content_n,
                                  const Buf* openai_calls) {
    Buf canonical = {0};
    buf_puts(&canonical, "[\"assistant\",");
    char* trimmed = trim_copy(content, content_n);
    json_put_str(&canonical, trimmed);
    free(trimmed);
    buf_puts(&canonical, ",[");
    JVal* calls = openai_calls->p ? json_parse(openai_calls->p, openai_calls->n) : NULL;
    for (size_t i = 0; calls && calls->type == J_ARR && i < calls->count; i++) {
        if (i) buf_putc(&canonical, ',');
        const JVal* call = calls->items[i];
        const JVal* function = json_get(call, "function");
        buf_putc(&canonical, '[');
        const JVal* id = json_get(call, "id");
        if (id) json_put_value(&canonical, id);
        else buf_puts(&canonical, "null");
        buf_putc(&canonical, ',');
        json_put_value(&canonical, json_get(function, "name"));
        buf_putc(&canonical, ',');
        const JVal* arguments = json_get(function, "arguments");
        JVal* parsed = arguments && arguments->type == J_STR ?
            json_parse(arguments->str, arguments->len) : NULL;
        if (parsed && parsed->type == J_OBJ) json_put_canonical(&canonical, parsed);
        else buf_puts(&canonical, "{}");
        json_free(parsed);
        buf_putc(&canonical, ']');
    }
    json_free(calls);
    buf_puts(&canonical, "]]\n");
    sha_add(hash, canonical.p, canonical.n);
    buf_free(&canonical);
}

static void fingerprint_key(const CC_SHA256_CTX* hash, char out[65]) {
    static const char hex[] = "0123456789abcdef";
    CC_SHA256_CTX copy = *hash;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &copy);
    for (size_t i = 0; i < sizeof digest; i++) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 15];
    }
    out[64] = 0;
}

static Known* mapping_pop(Proxy* proxy, const char* key) {
    Known** link = &proxy->mapping.known;
    while (*link) {
        if (!strcmp((*link)->key, key)) {
            Known* found = *link;
            *link = found->next;
            found->next = NULL;
            return found;
        }

        link = &(*link)->next;
    }
    return NULL;
}

static int mapping_running_locked(Proxy* proxy, const char* conversation) {
    for (size_t i = 0; i < proxy->mapping.n_running; i++)
        if (!strcmp(proxy->mapping.running[i], conversation)) return 1;
    return 0;
}

static int mapping_generating(Proxy* proxy) {
    pthread_mutex_lock(&proxy->lock);
    int result = proxy->mapping.attempts > 1;
    pthread_mutex_unlock(&proxy->lock);
    return result;
}

static void mapping_started(Proxy* proxy, const char* conversation) {
    pthread_mutex_lock(&proxy->lock);
    Mapping* mapping = &proxy->mapping;
    int changed = strcmp(mapping->opened, conversation);
    snprintf(mapping->opened, sizeof mapping->opened, "%s", conversation);
    if (!mapping_running_locked(proxy, conversation) &&
        mapping->n_running < sizeof mapping->running / sizeof mapping->running[0]) {
        snprintf(mapping->running[mapping->n_running], sizeof mapping->running[0], "%s", conversation);
        mapping->n_running++;
    }
    if (changed) mapping_save_locked(proxy);
    pthread_mutex_unlock(&proxy->lock);
}

static void mapping_finished(Proxy* proxy, const char* conversation) {
    pthread_mutex_lock(&proxy->lock);
    Mapping* mapping = &proxy->mapping;
    if (conversation && *conversation) {
        for (size_t i = 0; i < mapping->n_running; i++) {
            if (!strcmp(mapping->running[i], conversation)) {
                strcpy(mapping->running[i], mapping->running[mapping->n_running - 1]);
                mapping->n_running--;
                break;
            }
        }
    }
    if (mapping->attempts) mapping->attempts--;
    pthread_mutex_unlock(&proxy->lock);
}

static char* mapping_prepare(Proxy* proxy, const char* target) {
    pthread_mutex_lock(&proxy->lock);
    Mapping* mapping = &proxy->mapping;
    mapping->attempts++;
    char* previous = NULL;
    if (mapping->opened[0] &&
        (!target || strcmp(mapping->opened, target)) &&
        !mapping_running_locked(proxy, mapping->opened)) {
        previous = str_dup_n(mapping->opened, strlen(mapping->opened));
        mapping->opened[0] = 0;
        mapping_save_locked(proxy);
    }
    pthread_mutex_unlock(&proxy->lock);
    if (previous) {
        Buf request = {0};
        buf_puts(&request, "{\"v\":1,\"op\":\"conversation.release\",\"id\":");
        json_put_str(&request, previous);
        buf_putc(&request, '}');
        JVal* reply = native_unary(proxy, request.p);
        (void)reply;
        json_free(reply);
        buf_free(&request);
        free(previous);
    }
    return NULL;
}

static void mapping_remember(Proxy* proxy, const char* key, const char* conversation, int messages) {
    Known* old = mapping_pop(proxy, key);
    Known* item = old ? old : calloc(1, sizeof *item);
    if (!item) return;
    snprintf(item->key, sizeof item->key, "%s", key);
    snprintf(item->conversation, sizeof item->conversation, "%s", conversation);
    item->messages = messages;
    item->next = NULL;
    Known** last = &proxy->mapping.known;
    size_t count = 1;
    while (*last) {
        last = &(*last)->next;
        count++;
    }
    *last = item;
    while (count > proxy->mapping.limit && proxy->mapping.known) {
        Known* oldest = proxy->mapping.known;
        proxy->mapping.known = oldest->next;
        free(oldest);
        count--;
    }
    mapping_save_locked(proxy);
}

static const JVal* tool_choice_name(const JVal* choice) {
    if (!choice || choice->type != J_OBJ) return NULL;
    const JVal* type = json_get(choice, "type");
    const JVal* function = json_get(choice, "function");
    if (!streq(type, "function") || !function || function->type != J_OBJ) return NULL;
    return json_get(function, "name");
}

static int text_parts(Buf* out, const JVal* content, int allow_media) {
    if (content && content->type == J_STR) {
        json_put_value(out, content);
        return 0;
    }
    if (!content || content->type != J_ARR) return -1;
    buf_putc(out, '[');
    int first = 1;
    for (size_t i = 0; i < content->count; i++) {
        const JVal* part = content->items[i];
        const JVal* type = json_get(part, "type");
        if (!type || type->type != J_STR) return -1;
        if (!strcmp(type->str, "text")) {
            const JVal* text = json_get(part, "text");
            if (!text || text->type != J_STR) return -1;
            if (!first) buf_putc(out, ',');
            buf_puts(out, "{\"type\":\"text\",\"text\":");
            json_put_value(out, text);
            buf_putc(out, '}');
            first = 0;
        } else if (allow_media &&
                   (!strcmp(type->str, "image_url") || !strcmp(type->str, "video_url"))) {
            const char* media = type->str;
            const JVal* url = json_get(part, media);
            if (url && url->type == J_OBJ) url = json_get(url, "url");
            if (!url || url->type != J_STR) return -1;
            if (!first) buf_putc(out, ',');
            buf_puts(out, "{\"type\":");
            json_put_string(out, !strcmp(media, "image_url") ? "image" : "video",
                            !strcmp(media, "image_url") ? 5 : 5);
            buf_puts(out, ",\"url\":");
            json_put_value(out, url);
            buf_putc(out, '}');
            first = 0;
        } else {
            return -1;
        }
    }
    buf_putc(out, ']');
    return 0;
}

static int native_message(Buf* out, const JVal* message, char** role_out) {
    if (!message || message->type != J_OBJ) return -1;
    const JVal* role = json_get(message, "role");
    const JVal* content = json_get(message, "content");
    if (!role || role->type != J_STR) return -1;
    *role_out = role->str;
    if (!strcmp(role->str, "developer")) role = NULL;
    buf_putc(out, '{');
    if (role && !strcmp(role->str, "user")) {
        append_json_field(out, "role", role);
        buf_puts(out, ",\"content\":");
        if (text_parts(out, content, 1)) return -1;
    } else if (role && !strcmp(role->str, "assistant")) {
        append_json_field(out, "role", role);
        buf_puts(out, ",\"content\":");
        if (!content || content->type == J_NULL) buf_puts(out, "\"\"");
        else if (content->type == J_STR) json_put_value(out, content);
        else return -1;
        const JVal* calls = json_get(message, "tool_calls");
        if (calls) {
            if (calls->type != J_ARR || !calls->count) return -1;
            buf_puts(out, ",\"tool_calls\":[");
            for (size_t i = 0; i < calls->count; i++) {
                const JVal* call = calls->items[i];
                const JVal* function = json_get(call, "function");
                const JVal* name = json_get(function, "name");
                const JVal* arguments = json_get(function, "arguments");
                if (!function || function->type != J_OBJ || !name || name->type != J_STR ||
                    !name->len || !arguments) return -1;
                JVal* parsed = NULL;
                if (arguments->type == J_STR && arguments->str[0]) {
                    parsed = json_parse(arguments->str, arguments->len);
                    if (!parsed || parsed->type != J_OBJ) {
                        json_free(parsed);
                        return -1;
                    }
                } else if (arguments->type != J_OBJ) {
                    return -1;
                }
                if (i) buf_putc(out, ',');
                buf_putc(out, '{');
                const JVal* id = json_get(call, "id");
                if (id) {
                    if (id->type != J_STR) {
                        json_free(parsed);
                        return -1;
                    }
                    append_json_field(out, "id", id);
                    buf_putc(out, ',');
                }
                append_json_field(out, "name", name);
                buf_puts(out, ",\"arguments\":");
                json_put_value(out, parsed ? parsed : arguments);
                buf_putc(out, '}');
                json_free(parsed);
            }
            buf_putc(out, ']');
        }
    } else if (role && !strcmp(role->str, "tool")) {
        const JVal* call = json_get(message, "tool_call_id");
        if (!call || call->type != J_STR || !call->len || !content || content->type != J_STR)
            return -1;
        buf_puts(out, "\"role\":\"tool\",\"call\":");
        json_put_value(out, call);
        buf_puts(out, ",\"content\":");
        json_put_value(out, content);
    } else if ((!role && *role_out && !strcmp(*role_out, "developer")) ||
               (role && !strcmp(role->str, "system"))) {
        buf_puts(out, "\"role\":\"system\",\"content\":");
        if (!content || content->type != J_STR) return -1;
        json_put_value(out, content);
    } else {
        return -1;
    }
    buf_putc(out, '}');
    return 0;
}

static int native_tools(Buf* out, const JVal* body) {
    const JVal* tools = json_get(body, "tools");
    const JVal* choice = json_get(body, "tool_choice");
    if (choice && choice->type == J_STR &&
        strcmp(choice->str, "auto") && strcmp(choice->str, "none") && strcmp(choice->str, "required"))
        return -1;
    if (choice && choice->type != J_STR && choice->type != J_OBJ) return -1;
    if (!tools) return 0;
    if (tools->type != J_ARR) return -1;
    if (choice && choice->type == J_STR && !strcmp(choice->str, "none")) return 0;
    buf_puts(out, ",\"tools\":[");
    int used = 0;
    const JVal* named = tool_choice_name(choice);
    for (size_t i = 0; i < tools->count; i++) {
        const JVal* tool = tools->items[i];
        const JVal* type = json_get(tool, "type");
        const JVal* function = json_get(tool, "function");
        const JVal* name = json_get(function, "name");
        const JVal* parameters = json_get(function, "parameters");
        if (!streq(type, "function") || !function || function->type != J_OBJ ||
            !name || name->type != J_STR || !name->len ||
            (parameters && parameters->type != J_OBJ)) return -1;
        if (named && strcmp(named->str, name->str)) continue;
        if (used++) buf_putc(out, ',');
        buf_putc(out, '{');
        append_json_field(out, "name", name);
        const JVal* description = json_get(function, "description");
        if (description) {
            if (description->type != J_STR) return -1;
            buf_putc(out, ',');
            append_json_field(out, "description", description);
        }
        buf_puts(out, ",\"parameters\":");
        if (parameters) json_put_value(out, parameters);
        else buf_puts(out, "{}");
        buf_putc(out, '}');
    }
    if (named && !used) return -1;
    buf_putc(out, ']');
    return 0;
}

static void turn_with_conversation(Buf* out, const JVal* request, const char* conversation,
                                   int expect_messages, int keep_history) {
    buf_putc(out, '{');
    int comma = 0;
    for (size_t i = 0; i < request->count; i++) {
        if ((!keep_history && !strcmp(request->keys[i], "history")) ||
            !strcmp(request->keys[i], "conversation") ||
            !strcmp(request->keys[i], "expect_messages")) continue;
        if (comma) buf_putc(out, ',');
        append_json_field(out, request->keys[i], request->items[i]);
        comma = 1;
    }
    if (comma) buf_putc(out, ',');
    buf_puts(out, "\"conversation\":");
    json_put_str(out, conversation);
    if (expect_messages >= 0) buf_printf(out, ",\"expect_messages\":%d", expect_messages);
    buf_putc(out, '}');
}


static int native_turn(Buf* out, const JVal* body, int* managed) {
    const JVal* messages = json_get(body, "messages");
    const JVal* model = json_get(body, "model");
    const JVal* session = json_get(body, "moirai_session_id");
    if (!messages || messages->type != J_ARR || !messages->count) return -1;
    if (model && model->type != J_STR) return -1;
    *managed = session != NULL;
    if (session && (session->type != J_STR || !valid_session(session->str))) return -1;
    if (session && !model) return -1;

    JVal** converted = calloc(messages->count, sizeof *converted);
    char** roles = calloc(messages->count, sizeof *roles);
    if (!converted || !roles) return -1;
    size_t n = messages->count;
    Buf message_buffer = {0};
    for (size_t i = 0; i < n; i++) {
        Buf one = {0};
        if (native_message(&one, messages->items[i], &roles[i])) {
            buf_free(&one);
            for (size_t j = 0; j < i; j++) json_free(converted[j]);
            free(converted);
            free(roles);
            buf_free(&message_buffer);
            return -1;
        }

converted[i] = json_parse(one.p, one.n);
buf_free(&one);
if (!converted[i]) {
    for (size_t j = 0; j < i; j++) json_free(converted[j]);
    free(converted);
    free(roles);
    buf_free(&message_buffer);
    return -1;
}
    }

    size_t trailing = 0;
    while (trailing < n && !strcmp(roles[n - 1 - trailing], "tool")) trailing++;
    size_t history_n = trailing ? n - trailing : n - 1;
    int okay = 1;
    if (!trailing && strcmp(roles[n - 1], "user")) okay = 0;
    if (session && history_n) okay = 0;
    if (trailing && session && !strcmp(session->str, "new")) okay = 0;
    if (!okay) {
for (size_t i = 0; i < n; i++) json_free(converted[i]);
free(converted);
free(roles);
return -1;
    }

    buf_puts(out, "{\"v\":1,\"op\":\"turn\"");
    if (model) {
buf_puts(out, ",\"model\":");
json_put_value(out, model);
    }
    if (session) {
buf_puts(out, ",\"conversation\":");
json_put_value(out, session);
    } else if (history_n) {
buf_puts(out, ",\"history\":[");
for (size_t i = 0; i < history_n; i++) {
    if (i) buf_putc(out, ',');
    json_put_value(out, converted[i]);
}
buf_putc(out, ']');
    }
    if (native_tools(out, body)) {
for (size_t i = 0; i < n; i++) json_free(converted[i]);
free(converted);
free(roles);
return -1;
    }
    const JVal* kwargs = json_get(body, "chat_template_kwargs");
    if (kwargs && kwargs->type != J_OBJ) {
for (size_t i = 0; i < n; i++) json_free(converted[i]);
free(converted);
free(roles);
return -1;
    }
    const JVal* thinking = kwargs ? json_get(kwargs, "enable_thinking") : NULL;
    const JVal* effort = kwargs ? json_get(kwargs, "reasoning_effort") : NULL;
    if (!thinking) thinking = json_get(body, "enable_thinking");
    if (!effort) effort = json_get(body, "reasoning_effort");
    if (thinking) {
buf_puts(out, ",\"thinking\":");
json_put_value(out, thinking);
    }
    const JVal* tool_list = json_get(body, "tools");
    const JVal* tool_choice = json_get(body, "tool_choice");
    int active_tools = tool_list && tool_list->type == J_ARR && tool_list->count &&
        (!tool_choice || tool_choice->type != J_STR ||
         strcmp(tool_choice->str, "none"));
    int thinking_disabled = thinking && thinking->type == J_BOOL && !thinking->boolean;
    if ((!effort || effort->type == J_NULL) && active_tools && !thinking_disabled) {
buf_puts(out, ",\"effort\":\"low\"");
    } else if (effort) {
buf_puts(out, ",\"effort\":");
json_put_value(out, effort);
    }
    buf_puts(out, ",\"input\":");
    if (trailing) {
buf_puts(out, "{\"role\":\"tool_results\",\"results\":[");
for (size_t i = history_n; i < n; i++) {
    if (i != history_n) buf_putc(out, ',');
    const JVal* call = json_get(converted[i], "call");
    const JVal* content = json_get(converted[i], "content");
    buf_puts(out, "{\"call\":");
    json_put_value(out, call);
    buf_puts(out, ",\"content\":");
    json_put_value(out, content);
    buf_putc(out, '}');
}
buf_puts(out, "]}");
    } else {
json_put_value(out, converted[n - 1]);
    }
    buf_putc(out, '}');
    for (size_t i = 0; i < n; i++) json_free(converted[i]);
    free(converted);
    free(roles);
    buf_free(&message_buffer);
    return 0;
}

static int native_connect(Proxy* proxy) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un address;
    memset(&address, 0, sizeof address);
    address.sun_family = AF_UNIX;
    if (strlen(proxy->socket_path) >= sizeof address.sun_path) {
        close(fd);
        errno = ENAMETOOLONG;
        return -1;
    }
    strcpy(address.sun_path, proxy->socket_path);
    if (connect(fd, (struct sockaddr*)&address, sizeof address)) {
        close(fd);
        return -1;
    }
    return fd;
}

static int native_write(int fd, const char* body, size_t n) {
    if (!n || n > MAX_FRAME_BYTES) return -1;
    uint32_t length = htonl((uint32_t)n);
    return write_all(fd, (char*)&length, 4) || write_all(fd, body, n) ? -1 : 0;
}

static JVal* native_frame(int fd) {
    uint32_t length;
    if (read_exact(fd, (char*)&length, 4)) return NULL;
    length = ntohl(length);
    if (!length || length > MAX_FRAME_BYTES) return NULL;
    char* body = malloc(length + 1);
    if (!body) return NULL;
    if (read_exact(fd, body, length)) {
        free(body);
        return NULL;
    }
    body[length] = 0;
    JVal* value = json_parse(body, length);
    free(body);
    return value;
}

static JVal* native_unary(Proxy* proxy, const char* request) {
    int fd = native_connect(proxy);
    if (fd < 0) return NULL;
    int rc = native_write(fd, request, strlen(request));
    JVal* reply = rc ? NULL : native_frame(fd);
    close(fd);
    return reply;
}

static const char* proxy_default_model(Proxy* proxy) {
    pthread_mutex_lock(&proxy->lock);
    if (!proxy->default_model) {
        JVal* models = native_unary(proxy, "{\"v\":1,\"op\":\"models\"}");
        const JVal* value = json_get(models, "default");
        if (value && value->type == J_STR)
            proxy->default_model = str_dup_n(value->str, value->len);
        json_free(models);
    }
    const char* result = proxy->default_model ? proxy->default_model : proxy->config_default_model;
    pthread_mutex_unlock(&proxy->lock);
    return result;
}

static void response_headers(int fd, int status, const char* content_type, const char* origin,
                             Proxy* proxy, const char* extra, int extra_n) {
    const char* reason = status == 200 ? "OK" :
        status == 204 ? "No Content" :
        status == 400 ? "Bad Request" :
        status == 401 ? "Unauthorized" :
        status == 403 ? "Forbidden" :
        status == 404 ? "Not Found" :
        status == 408 ? "Request Timeout" :
        status == 409 ? "Conflict" :
        status == 429 ? "Too Many Requests" :
        status == 503 ? "Service Unavailable" : "Bad Gateway";
    Buf out = {0};
    buf_printf(&out, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\n", status, reason, content_type);
    if (!proxy->n_origins) {
        buf_puts(&out, "Access-Control-Allow-Origin: *\r\n");
    } else if (origin) {
        for (size_t i = 0; i < proxy->n_origins; i++)
            if (!strcmp(origin, proxy->allowed_origins[i])) {
                buf_printf(&out, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", origin);
                break;
            }
    }
    buf_puts(&out, "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Connection: close\r\n");
    if (extra && extra_n) buf_put(&out, extra, (size_t)extra_n);
    buf_puts(&out, "\r\n");
    write_all(fd, out.p, out.n);
    buf_free(&out);
}

static void response_text_json(int fd, int status, const char* json, const char* origin, Proxy* proxy,
                               const char* extra) {
    Buf headers = {0};
    if (extra) buf_puts(&headers, extra);
    buf_printf(&headers, "Content-Length: %zu\r\n", strlen(json));
    response_headers(fd, status, "application/json", origin, proxy, headers.p, (int)headers.n);
    write_all(fd, json, strlen(json));
    buf_free(&headers);
}

static void response_error(int fd, int status, const char* message, const char* origin, Proxy* proxy) {
    Buf body = {0};
    buf_puts(&body, "{\"error\":{\"message\":");
    json_put_str(&body, message);
    buf_puts(&body, ",\"type\":\"moirai_error\"}}");
    char* text = str_dup_n(body.p, body.n);
    response_text_json(fd, status, text, origin, proxy, NULL);
    free(text);
    buf_free(&body);
}

static int constant_equal(const char* a, const char* b) {
    size_t alen = strlen(a), blen = strlen(b);
    size_t n = alen > blen ? alen : blen;
    unsigned diff = (unsigned)(alen ^ blen);
    for (size_t i = 0; i < n; i++) {
        unsigned char x = i < alen ? (unsigned char)a[i] : 0;
        unsigned char y = i < blen ? (unsigned char)b[i] : 0;
        diff |= x ^ y;
    }
    return diff == 0;
}

static int security_allowed(Proxy* proxy, const char* origin, const char* authorization,
                            int fd) {
    if (proxy->n_origins && origin) {
        int found = 0;
        for (size_t i = 0; i < proxy->n_origins; i++)
            found |= !strcmp(origin, proxy->allowed_origins[i]);
        if (!found) {
            response_error(fd, 403, "origin is not allowed", origin, proxy);
            return 0;
        }
    }
    if (!proxy->auth_token_env) return 1;
    const char* token = getenv(proxy->auth_token_env);
    if (!token || !*token) {
        response_error(fd, 503, "authentication is unavailable", origin, proxy);
        return 0;
    }
    if (!authorization || strncmp(authorization, "Bearer ", 7)) {
        response_error(fd, 401, "bearer authentication required", origin, proxy);
        return 0;
    }
    if (!constant_equal(authorization + 7, token)) {
        response_error(fd, 403, "invalid bearer token", origin, proxy);
        return 0;
    }
    return 1;
}

static int native_error_status(const JVal* error) {
    const JVal* code = json_get(error, "code");
    if (streq(code, "queue_full")) return 429;
    if (streq(code, "busy") || streq(code, "shutting_down")) return 503;
    if (streq(code, "invalid_request") || streq(code, "unsupported") ||
        streq(code, "context_length_exceeded")) return 400;
    if (streq(code, "invalid_tool_output")) return 422;
    if (streq(code, "not_found")) return 404;
    if (streq(code, "conversation_busy") || streq(code, "conflict")) return 409;
    if (streq(code, "engine_failed")) return 502;
    return 502;
}

static void send_native_error(int fd, const JVal* error, const char* origin, Proxy* proxy) {
    int status = native_error_status(error);
    const JVal* code = json_get(error, "code");
    const JVal* message = json_get(error, "message");
    const char* text = message && message->type == J_STR ? message->str : "the gateway failed";
    const char* retry = (streq(code, "queue_full") || streq(code, "busy")) ?
        "Retry-After: 1\r\n" : NULL;
    if (retry) {
        response_headers(fd, status, "application/json", origin, proxy,
                         "Retry-After: 1\r\nContent-Length: 0\r\n", 35);
        return;
    }
    Buf body = {0};
    if (streq(code, "context_length_exceeded")) {
        buf_puts(&body, "{\"error\":{\"message\":");
        json_put_str(&body, text);
        buf_puts(&body, ",\"type\":\"invalid_request_error\",\"param\":\"messages\","
                        "\"code\":\"context_length_exceeded\"}}");
    } else if (streq(code, "invalid_tool_output")) {
        buf_puts(&body, "{\"error\":{\"message\":");
        json_put_str(&body, text);
        buf_puts(&body, ",\"type\":\"invalid_tool_output\",\"code\":\"invalid_tool_output\"}}");
    } else {
        buf_puts(&body, "{\"error\":{\"message\":");
        json_put_str(&body, text);
        buf_puts(&body, ",\"type\":\"moirai_error\"}}");
    }
    char* copy = str_dup_n(body.p, body.n);
    response_text_json(fd, status, copy, origin, proxy, NULL);
    free(copy);
    buf_free(&body);
}

static void random_hex(char out[33]) {
    static const char hex[] = "0123456789abcdef";
    unsigned char bytes[16];
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0 || read_exact(fd, (char*)bytes, sizeof bytes)) {
        unsigned seed = (unsigned)time(NULL) ^ (unsigned)getpid();
        for (size_t i = 0; i < sizeof bytes; i++) {
            seed = seed * 1103515245u + 12345u;
            bytes[i] = (unsigned char)(seed >> 16);
        }
    }
    if (fd >= 0) close(fd);
    for (size_t i = 0; i < sizeof bytes; i++) {
        out[2 * i] = hex[bytes[i] >> 4];
        out[2 * i + 1] = hex[bytes[i] & 15];
    }
    out[32] = 0;
}

static const char* finish_reason(const JVal* frame) {
    const JVal* finish = json_get(frame, "finish");
    if (streq(finish, "length")) return "length";
    if (streq(finish, "tool_calls")) return "tool_calls";
    return "stop";
}

static void add_tool_delta(Buf* out, const JVal* frame, int* call_index) {
    const JVal* id = json_get(frame, "id");
    const JVal* name = json_get(frame, "name");
    const JVal* arguments = json_get(frame, "arguments");
    Buf encoded = {0};
    if (arguments) json_put_value(&encoded, arguments);
    else buf_puts(&encoded, "{}");
    buf_puts(out, "{\"index\":");
    buf_printf(out, "%d", (*call_index)++);
    buf_puts(out, ",\"id\":");
    json_put_value(out, id);
    buf_puts(out, ",\"type\":\"function\",\"function\":{\"name\":");
    json_put_value(out, name);
    buf_puts(out, ",\"arguments\":");
    json_put_string(out, encoded.p ? encoded.p : "{}", encoded.n);
    buf_puts(out, "}}");
    buf_free(&encoded);
}

static void stream_chunk(int fd, const char* cid, const char* model, Buf* delta,
                         const char* finish) {
    Buf out = {0};
    buf_puts(&out, "data: {\"id\":\"chatcmpl-");
    buf_puts(&out, cid);
    buf_puts(&out, "\",\"object\":\"chat.completion.chunk\",\"created\":");
    buf_printf(&out, "%ld", (long)time(NULL));
    buf_puts(&out, ",\"model\":");
    json_put_str(&out, model);
    buf_puts(&out, ",\"choices\":[{\"index\":0,\"delta\":");
    buf_put(&out, delta->p, delta->n);
    buf_puts(&out, ",\"finish_reason\":");
    if (finish) json_put_str(&out, finish);
    else buf_puts(&out, "null");
    buf_puts(&out, "}]}\n\n");
    write_all(fd, out.p, out.n);
    buf_free(&out);
}

static void stream_raw(int fd, const char* json) {
    Buf out = {0};
    buf_puts(&out, "data: ");
    buf_puts(&out, json);
    buf_puts(&out, "\n\n");
    write_all(fd, out.p, out.n);
    buf_free(&out);
}

static int collect_chat(int fd, Proxy* proxy, const JVal* body, int stream,
                        const char* origin) {
    Buf request = {0}, current = {0};
    int managed = 0;
    if (native_turn(&request, body, &managed)) {
        response_error(fd, 400, "bad request: invalid OpenAI chat-completions body", origin, proxy);
        buf_free(&request);
        return 0;
    }
    JVal* request_json = json_parse(request.p, request.n);
    if (!request_json) {
        response_error(fd, 400, "bad request: invalid native turn", origin, proxy);
        buf_free(&request);
        return 0;
    }
    const JVal* model_value = json_get(body, "model");
    const char* model = model_value && model_value->type == J_STR ?
        model_value->str : proxy_default_model(proxy);
    if (!model) model = "unknown";
    Mapping* mapping = &proxy->mapping;
    Known* found = NULL;
    CC_SHA256_CTX base_hash;
    int mapped = mapping->enabled && !managed;
    const JVal* history = json_get(request_json, "history");
    const JVal* input = json_get(request_json, "input");
    char session_prefix[65] = {0};
    if (mapped) {
        CC_SHA256_Init(&base_hash);
        Buf model_json = {0};
        json_put_str(&model_json, model);
        sha_add(&base_hash, model_json.p, model_json.n);
        sha_add(&base_hash, "\n", 1);
        buf_free(&model_json);
        for (size_t i = 0; history && history->type == J_ARR && i < history->count; i++)
            feed_native_message(&base_hash, history->items[i]);
        fingerprint_key(&base_hash, session_prefix);
        pthread_mutex_lock(&proxy->lock);
        found = mapping_pop(proxy, session_prefix);
        if (found) mapping_save_locked(proxy);
        pthread_mutex_unlock(&proxy->lock);
    }
    int tool_results = input && streq(json_get(input, "role"), "tool_results");
    int attempt = 0;
    int total_attempts = mapped
        ? (found ? (tool_results ? 2 : 3) : (tool_results ? 1 : 2))
        : 1;
    int native = -1;
    JVal* first = NULL;
    time_t deadline = time(NULL) + 30;
try_attempt:
    buf_free(&current);
    if (mapped && found && attempt == 0)
        turn_with_conversation(&current, request_json, found->conversation, found->messages, 0);
    else if (mapped && !tool_results &&
             ((!found && attempt == 0) || (found && attempt == 1)))
        turn_with_conversation(&current, request_json, "new", -1, 1);
    else buf_put(&current, request.p, request.n);
    if (!current.n) buf_put(&current, request.p, request.n);
    const char* target = mapped && ((found && attempt < 2) || (!found && attempt == 0)) ?
        (found && attempt == 0 ? found->conversation : "new") : NULL;
    mapping_prepare(proxy, target);
    native = native_connect(proxy);
    if (native < 0) {
        mapping_finished(proxy, NULL);
        response_error(fd, 503, "the gateway is not available", origin, proxy);
        goto complete;
    }
    if (native_write(native, current.p, current.n)) {
        close(native);
        mapping_finished(proxy, NULL);
        response_error(fd, 503, "the gateway connection failed", origin, proxy);
        goto complete;
    }
    first = native_frame(native);
    if (!first) {
        close(native);
        mapping_finished(proxy, NULL);
        response_error(fd, 502, "the gateway closed the connection", origin, proxy);
        goto complete;
    }
    const JVal* event = json_get(first, "event");
    if (streq(event, "error")) {
        const JVal* error = json_get(first, "error");
        const JVal* code = json_get(error, "code");
        int fallback = mapped && attempt + 1 < total_attempts &&
            (streq(code, "conflict") || streq(code, "conversation_busy") ||
             streq(code, "not_found") || streq(code, "unsupported") ||
             streq(code, "invalid_request"));
        int other_busy = mapped && streq(code, "conversation_busy") &&
            mapping_generating(proxy) && time(NULL) < deadline;
        if (other_busy) {
            json_free(first);
            first = NULL;
            close(native);
            mapping_finished(proxy, NULL);
            struct timespec delay = {0, 250000000};
            nanosleep(&delay, NULL);
            goto try_attempt;
        }
        if (fallback) {
            json_free(first);
            first = NULL;
            close(native);
            mapping_finished(proxy, NULL);
            attempt++;
            goto try_attempt;
        }
        send_native_error(fd, error, origin, proxy);
        json_free(first);
        close(native);
        mapping_finished(proxy, NULL);
        goto complete;
    }

    char session[SESSION_ID_LEN + 1] = {0};
    const JVal* started = streq(event, "started") ? json_get(first, "conversation") : NULL;
    if (started && started->type == J_STR)
        snprintf(session, sizeof session, "%.*s", (int)started->len, started->str);
    if (mapped && session[0]) mapping_started(proxy, session);
    JVal* pending = NULL;
    if (session[0]) {
        pending = native_frame(native);
        if (!pending) {
            json_free(first);
            close(native);
            response_error(fd, 502, "the gateway closed the connection", origin, proxy);
            mapping_finished(proxy, session);
            goto complete;
        }
        if (streq(json_get(pending, "event"), "error")) {
            send_native_error(fd, json_get(pending, "error"), origin, proxy);
            json_free(pending);
            json_free(first);
            close(native);
            mapping_finished(proxy, session);
            goto complete;
        }
    }
    char cid[33];
    random_hex(cid);
    if (stream) {
        Buf headers = {0};
        if (session[0] && (managed || mapped))
            buf_printf(&headers, "X-Moirai-Session-Id: %s\r\n", session);
        buf_puts(&headers, "Cache-Control: no-cache\r\n");
        response_headers(fd, 200, "text/event-stream", origin, proxy, headers.p, (int)headers.n);
        buf_free(&headers);
        Buf initial = {0};
        buf_puts(&initial, "{\"role\":\"assistant\",\"content\":\"\"}");
        stream_chunk(fd, cid, model, &initial, NULL);
        buf_free(&initial);
    }

    Buf content = {0}, reasoning = {0}, calls = {0};
    const char* final = "stop";
    int n_calls = 0, stream_n_calls = 0, stream_failed = 0, completed = 0;
    int end_messages = 0;
    JVal* frame = first;
    int first_frame = 1;
    while (frame) {
        if (first_frame) {
            first_frame = 0;
        } else if (!frame) {
            break;
        }
        const JVal* event = json_get(frame, "event");
        const JVal* error = json_get(frame, "error");
        if (error && event && !strcmp(event->str, "error")) {
            if (!stream)
                send_native_error(fd, error, origin, proxy);
            else if (stream) {
                const JVal* message = json_get(error, "message");
                const JVal* code = json_get(error, "code");
                Buf raw = {0};
                buf_puts(&raw, "{\"error\":{\"message\":");
                if (message && message->type == J_STR) json_put_value(&raw, message);
                else buf_puts(&raw, "\"the backend failed\"");
                if (streq(code, "invalid_tool_output"))
                    buf_puts(&raw, ",\"type\":\"invalid_tool_output\",\"code\":\"invalid_tool_output\"");
                buf_puts(&raw, "}}");
                stream_raw(fd, raw.p);
                buf_free(&raw);
            }
            json_free(frame);
            frame = NULL;
            close(native);
            native = -1;
            stream_failed = 1;
            break;
        }
        if (streq(event, "reasoning")) {
            const JVal* text = json_get(frame, "text");
            if (text && text->type == J_STR) {
                buf_put(&reasoning, text->str, text->len);
                if (stream) {
                    Buf delta = {0};
                    if (proxy->reasoning_field) buf_puts(&delta, "{\"reasoning_content\":");
                    else buf_puts(&delta, "{\"content\":");
                    json_put_value(&delta, text);
                    buf_putc(&delta, '}');
                    stream_chunk(fd, cid, model, &delta, NULL);
                    buf_free(&delta);
                }
            }
        } else if (streq(event, "text")) {
            const JVal* text = json_get(frame, "text");
            if (text && text->type == J_STR) {
                if (stream && reasoning.n && !content.n && !proxy->reasoning_field) {
                    Buf delta = {0};
                    Buf joined = {0};
                    buf_puts(&joined, "</think>\n\n");
                    buf_put(&joined, text->str, text->len);
                    buf_puts(&delta, "{\"content\":");
                    json_put_string(&delta, joined.p, joined.n);
                    buf_putc(&delta, '}');
                    stream_chunk(fd, cid, model, &delta, NULL);
                    buf_free(&delta);
                    buf_free(&joined);
                } else if (stream) {
                    Buf delta = {0};
                    buf_puts(&delta, "{\"content\":");
                    json_put_value(&delta, text);
                    buf_putc(&delta, '}');
                    stream_chunk(fd, cid, model, &delta, NULL);
                    buf_free(&delta);
                }
                buf_put(&content, text->str, text->len);
            }
        } else if (streq(event, "warning")) {
            const JVal* message = json_get(frame, "message");
            if (message && message->type == J_STR) {
                Buf warning = {0};
                buf_puts(&warning, "\n[Memory warning: ");
                buf_put(&warning, message->str, message->len);
                buf_puts(&warning, "]\n");
                buf_put(&content, warning.p, warning.n);
                if (stream) {
                    Buf delta = {0};
                    buf_puts(&delta, "{\"content\":");
                    json_put_string(&delta, warning.p, warning.n);
                    buf_putc(&delta, '}');
                    stream_chunk(fd, cid, model, &delta, NULL);
                    buf_free(&delta);
                }
                buf_free(&warning);
            }
        } else if (streq(event, "tool_call")) {
            if (!calls.p) buf_puts(&calls, "[");
            else buf_putc(&calls, ',');
            add_tool_delta(&calls, frame, &n_calls);
            if (stream) {
                Buf delta = {0};
                buf_puts(&delta, "{\"tool_calls\":[");
                add_tool_delta(&delta, frame, &stream_n_calls);
                buf_puts(&delta, "]}");
                stream_chunk(fd, cid, model, &delta, NULL);
                buf_free(&delta);
            }
        } else if (streq(event, "end")) {
            const JVal* messages = json_get(frame, "messages");
            if (messages && messages->type == J_NUM) end_messages = (int)messages->num;
            completed = 1;
            final = finish_reason(frame);
            if (stream) {
                Buf delta = {0};
                buf_puts(&delta, "{}");
                stream_chunk(fd, cid, model, &delta, final);
                buf_free(&delta);
            }
            json_free(frame);
            frame = NULL;
            close(native);
            native = -1;
            break;
        }
        json_free(frame);
        frame = pending;
        if (pending) pending = NULL;
        else frame = native_frame(native);
    }
    if (native >= 0) {
        close(native);
        native = -1;
    }
    if (calls.p) buf_putc(&calls, ']');
    if (stream) {
        write_all(fd, "data: [DONE]\n\n", 13);
    }
    if (!stream && !completed && !stream_failed) {
        response_error(fd, 502, "the gateway closed the connection", origin, proxy);
    } else if (!stream && !stream_failed) {
        Buf body = {0};
        buf_puts(&body, "{\"id\":\"chatcmpl-");
        buf_puts(&body, cid);
        buf_puts(&body, "\",\"object\":\"chat.completion\",\"created\":");
        buf_printf(&body, "%ld", (long)time(NULL));
        buf_puts(&body, ",\"model\":");
        json_put_str(&body, model);
        buf_puts(&body, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        Buf final_content = {0};
        if (!proxy->reasoning_field) {
            buf_put(&final_content, reasoning.p, reasoning.n);
            if (reasoning.n && content.n) buf_puts(&final_content, "</think>\n\n");
        }
        buf_put(&final_content, content.p, content.n);
        if (final_content.n && !proxy->reasoning_field) json_put_string(&body, final_content.p, final_content.n);
        else if (final_content.n && proxy->reasoning_field) json_put_string(&body, content.p, content.n);
        else buf_puts(&body, "null");
        if (proxy->reasoning_field && reasoning.n) {
            buf_puts(&body, ",\"reasoning_content\":");
            json_put_string(&body, reasoning.p, reasoning.n);
        }
        if (calls.n) {
            buf_puts(&body, ",\"tool_calls\":");
            buf_put(&body, calls.p, calls.n);
        }
        buf_puts(&body, "},\"finish_reason\":");
        json_put_str(&body, n_calls ? "tool_calls" : final);
        buf_puts(&body, "}]");
        if (session[0] && managed) {
            buf_puts(&body, ",\"moirai_session_id\":");
            json_put_str(&body, session);
        }
        buf_putc(&body, '}');
        char* copy = str_dup_n(body.p, body.n);
        Buf headers = {0};
        if (session[0] && mapped)
            buf_printf(&headers, "X-Moirai-Session-Id: %s\r\n", session);
        response_text_json(fd, 200, copy, origin, proxy, headers.p);
        free(copy);
        buf_free(&headers);
        buf_free(&final_content);
        buf_free(&body);
    }
    if (mapped && completed && session[0]) {
        CC_SHA256_CTX final_hash = base_hash;
        if (input && input->type == J_OBJ) {
            const JVal* input_role = json_get(input, "role");
            if (streq(input_role, "tool_results")) {
                const JVal* results = json_get(input, "results");
                for (size_t i = 0; results && results->type == J_ARR && i < results->count; i++) {
                    Buf tool = {0};
                    buf_puts(&tool, "{\"role\":\"tool\",\"call\":");
                    json_put_value(&tool, json_get(results->items[i], "call"));
                    buf_puts(&tool, ",\"content\":");
                    json_put_value(&tool, json_get(results->items[i], "content"));
                    buf_putc(&tool, '}');
                    JVal* msg = json_parse(tool.p, tool.n);
                    if (msg) feed_native_message(&final_hash, msg);
                    json_free(msg);
                    buf_free(&tool);
                }
            } else {
                feed_native_message(&final_hash, input);
            }
        }
        Buf final_content = {0};
        if (!proxy->reasoning_field) {
            buf_put(&final_content, reasoning.p, reasoning.n);
            if (reasoning.n && content.n) buf_puts(&final_content, "</think>\n\n");
        }
        buf_put(&final_content, content.p, content.n);
        feed_openai_assistant(&final_hash, final_content.p ? final_content.p : "",
                              final_content.n, &calls);
        buf_free(&final_content);
        char key[65];
        fingerprint_key(&final_hash, key);
        pthread_mutex_lock(&proxy->lock);
        mapping_remember(proxy, key, session, end_messages);
        pthread_mutex_unlock(&proxy->lock);
    }
    mapping_finished(proxy, session);
    buf_free(&content);
    buf_free(&reasoning);
    buf_free(&calls);
complete:
    free(found);
    json_free(request_json);
    buf_free(&request);
    buf_free(&current);
    return 0;
}

static void models_reply(int fd, Proxy* proxy, const char* origin) {
    JVal* reply = native_unary(proxy, "{\"v\":1,\"op\":\"models\"}");
    if (!reply || !json_get(reply, "ok") || !json_get(reply, "ok")->boolean) {
        response_error(fd, 503, "the gateway is not available", origin, proxy);
        json_free(reply);
        return;
    }
    const JVal* models = json_get(reply, "models");
    if (!models || models->type != J_ARR) {
        response_error(fd, 502, "the gateway sent an invalid model list", origin, proxy);
        json_free(reply);
        return;
    }
    Buf body = {0};
    buf_puts(&body, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0; i < models->count; i++) {
        const JVal* model = models->items[i];
        const JVal* id = json_get(model, "id");
        const JVal* capabilities = json_get(model, "capabilities");
        if (!id || id->type != J_STR) continue;
        if (i) buf_putc(&body, ',');
        buf_puts(&body, "{\"id\":");
        json_put_value(&body, id);
        buf_printf(&body, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"moirae\"",
                   (long)time(NULL));
        buf_puts(&body, ",\"moirai\":{\"capabilities\":");
        if (capabilities) json_put_value(&body, capabilities);
        else buf_puts(&body, "{}");
        buf_puts(&body, "}}");
    }
    buf_puts(&body, "]}");
    char* copy = str_dup_n(body.p, body.n);
    response_text_json(fd, 200, copy, origin, proxy, NULL);
    free(copy);
    buf_free(&body);
    json_free(reply);
}

static void ready_reply(int fd, Proxy* proxy, const char* target, const char* origin) {
    Buf request = {0};
    buf_puts(&request, "{\"v\":1,\"op\":\"ready\"");
    const char* query = strchr(target, '?');
    if (query && !strncmp(query + 1, "model=", 6)) {
        const char* end = strchr(query + 7, '&');
        size_t n = end ? (size_t)(end - (query + 7)) : strlen(query + 7);
        if (n) {
            buf_puts(&request, ",\"model\":");
            json_put_string(&request, query + 7, n);
        }
    }
    buf_putc(&request, '}');
    JVal* reply = native_unary(proxy, request.p);
    buf_free(&request);
    if (!reply || !json_get(reply, "ok") || !json_get(reply, "ok")->boolean) {
        if (reply && json_get(reply, "error")) send_native_error(fd, json_get(reply, "error"), origin, proxy);
        else response_error(fd, 503, "the gateway is not available", origin, proxy);
        json_free(reply);
        return;
    }
    const JVal* ready = json_get(reply, "ready");
    int status = ready && ready->boolean ? 200 : 503;
    Buf body = {0};
    buf_putc(&body, '{');
    int comma = 0;
    for (size_t i = 0; i < reply->count; i++) {
        if (!strcmp(reply->keys[i], "ok")) continue;
        if (comma) buf_putc(&body, ',');
        json_put_string(&body, reply->keys[i], reply->key_lens[i]);
        buf_putc(&body, ':');
        json_put_value(&body, reply->items[i]);
        comma = 1;
    }
    buf_putc(&body, '}');
    char* copy = str_dup_n(body.p, body.n);
    response_text_json(fd, status, copy, origin, proxy, NULL);
    free(copy);
    buf_free(&body);
    json_free(reply);
}

static char* header_value(const char* headers, const char* wanted) {
    size_t n = strlen(wanted);
    const char* line = headers;
    while (*line) {
        if (!strncasecmp(line, wanted, n) && line[n] == ':') {
            const char* value = line + n + 1;
            while (*value == ' ' || *value == '\t') value++;
            const char* end = strstr(value, "\r\n");
            return str_dup_n(value, end ? (size_t)(end - value) : strlen(value));
        }
        const char* end = strstr(line, "\r\n");
        if (!end) return NULL;
        line = end + 2;
    }
    return NULL;
}

static int header_is_continue(const char* value) {
    if (!value) return 0;
    while (isspace((unsigned char)*value)) value++;
    const char* end = value + strlen(value);
    while (end > value && isspace((unsigned char)end[-1])) end--;
    size_t n = (size_t)(end - value);
    return n == strlen("100-continue") && !strncasecmp(value, "100-continue", n);
}

static const char* read_failure_reason(int error) {
    if (!error) return "eof";
    if (error == EAGAIN || error == EWOULDBLOCK) return "timeout";
    return "read_error";
}

static void* handle_client(void* opaque) {
    Client* client = opaque;
    int fd = client->fd;
    Proxy* proxy = client->proxy;
    free(client);
    Buf input = {0};
    Buf headers = {0};
    Buf body = {0};
    char* origin = NULL;
    char* authorization = NULL;
    char chunk[4096];
    int failed = 0;
    int header_read_errno = 0;
    size_t header_n = 0;
    while (!failed && input.n < MAX_REQUEST_BYTES + MAX_HEADER_BYTES) {
        errno = 0;
        ssize_t got = read_retry(fd, chunk, sizeof chunk);
        if (got <= 0) {
            header_read_errno = errno;
            failed = 1;
            break;
        }
        buf_put(&input, chunk, (size_t)got);
        char* split = strstr(input.p, "\r\n\r\n");
        if (split) {
            header_n = (size_t)(split + 4 - input.p);
            if (header_n > MAX_HEADER_BYTES) {
                failed = 1;
                break;
            }
            buf_put(&body, split + 4, input.n - header_n);
            break;
        }
    }
    if (!input.p || !header_n || failed) {
        if (failed && input.n) {
            fprintf(stderr,
                    "moirai-proxy: incomplete request headers: received=%zu reason=%s errno=%d\n",
                    input.n, read_failure_reason(header_read_errno), header_read_errno);
        }
        goto done;
    }
    buf_put(&headers, input.p, header_n);
    buf_putc(&headers, 0);
    char saved = headers.p[header_n - 1];
    (void)saved;
    char* line_end = strstr(headers.p, "\r\n");
    if (!line_end) goto done;
    char* space = strchr(headers.p, ' ');
    if (!space) goto done;
    char* second = strchr(space + 1, ' ');
    if (!second || second > line_end) goto done;
    char method[16], target[2048];
    size_t method_n = (size_t)(space - headers.p);
    size_t target_n = (size_t)(second - (space + 1));
    if (method_n >= sizeof method || target_n >= sizeof target) goto done;
    memcpy(method, headers.p, method_n);
    method[method_n] = 0;
    memcpy(target, space + 1, target_n);
    target[target_n] = 0;
    char* raw = line_end + 2;
    origin = header_value(raw, "Origin");
    authorization = header_value(raw, "Authorization");
    if (!security_allowed(proxy, origin, authorization, fd)) goto done;
    free(authorization);
    authorization = NULL;
    char* path_end = strchr(target, '?');
    size_t path_n = path_end ? (size_t)(path_end - target) : strlen(target);
    while (path_n > 1 && target[path_n - 1] == '/') path_n--;
    char path[1024];
    if (path_n >= sizeof path) goto done;
    memcpy(path, target, path_n);
    path[path_n] = 0;

    if (!strcmp(method, "OPTIONS")) {
        response_headers(fd, 204, "application/json", origin, proxy, "Content-Length: 0\r\n", 19);
    } else if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !path[0])) {
        JVal* hello = native_unary(proxy, "{\"v\":1,\"op\":\"hello\"}");
        if (hello && json_get(hello, "ok") && json_get(hello, "ok")->boolean)
            response_text_json(fd, 200, "{\"status\":\"ok\"}", origin, proxy, NULL);
        else
            response_error(fd, 503, "the gateway is not available", origin, proxy);
        json_free(hello);
    } else if (!strcmp(method, "GET") && (!strcmp(path, "/v1/models") || !strcmp(path, "/models"))) {
        models_reply(fd, proxy, origin);
    } else if (!strcmp(method, "GET") &&
               (!strcmp(path, "/ready") || !strcmp(path, "/v1/moirai/readiness"))) {
        ready_reply(fd, proxy, target, origin);
    } else if (!strcmp(method, "POST") &&
               (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"))) {
        char* length_header = header_value(raw, "Content-Length");
        char* transfer = header_value(raw, "Transfer-Encoding");
        char* expect = header_value(raw, "Expect");
        errno = 0;
        char* after = NULL;
        long length = length_header ? strtol(length_header, &after, 10) : 0;
        if (transfer || errno || (after && *after) || length <= 0 ||
            (unsigned long)length > MAX_REQUEST_BYTES) {
            response_error(fd, 400, "request body must be between 1 byte and 32 MiB", origin, proxy);
            free(length_header);
            free(transfer);
            free(expect);
            goto done;
        }
        free(length_header);
        free(transfer);
        if (body.n > (size_t)length) {
            fprintf(stderr,
                    "moirai-proxy: invalid request body: expected=%ld received=%zu reason=extra_bytes\n",
                    length, body.n);
            response_error(fd, 400, "request body exceeds its declared Content-Length", origin, proxy);
            free(expect);
            goto done;
        }
        if (body.n < (size_t)length && header_is_continue(expect) &&
            write_all(fd, "HTTP/1.1 100 Continue\r\n\r\n",
                      sizeof("HTTP/1.1 100 Continue\r\n\r\n") - 1)) {
            free(expect);
            goto done;
        }
        free(expect);
        int body_read_errno = 0;
        while (body.n < (size_t)length) {
            size_t remaining = (size_t)length - body.n;
            size_t request_n = remaining < sizeof chunk ? remaining : sizeof chunk;
            errno = 0;
            ssize_t got = read_retry(fd, chunk, request_n);
            if (got <= 0) {
                body_read_errno = errno;
                break;
            }
            size_t take = (size_t)got;
            if (take > remaining) take = remaining;
            buf_put(&body, chunk, take);
        }
        if (body.n != (size_t)length) {
            const char* reason = read_failure_reason(body_read_errno);
            fprintf(stderr,
                    "moirai-proxy: incomplete request body: expected=%ld received=%zu reason=%s errno=%d\n",
                    length, body.n, reason, body_read_errno);
            response_error(fd, (body_read_errno == EAGAIN || body_read_errno == EWOULDBLOCK) ?
                          408 : 400,
                          (body_read_errno == EAGAIN || body_read_errno == EWOULDBLOCK) ?
                          "request body upload timed out" : "incomplete request body",
                          origin, proxy);
            buf_free(&body);
            goto done;
        }
        JVal* parsed = json_parse(body.p, body.n);
        if (!parsed || parsed->type != J_OBJ) {
            response_error(fd, 400, "bad request: request body must be a JSON object", origin, proxy);
            json_free(parsed);
            buf_free(&body);
            goto done;
        }
        const JVal* stream = json_get(parsed, "stream");
        collect_chat(fd, proxy, parsed, stream && stream->boolean, origin);
        json_free(parsed);
        buf_free(&body);
    } else {
        response_error(fd, 404, "not found", origin, proxy);
    }
done:
    free(origin);
    free(authorization);
    buf_free(&headers);
    buf_free(&body);
    buf_free(&input);
    close(fd);
    pthread_mutex_lock(&proxy->lock);
    proxy->workers--;
    if (!proxy->workers) pthread_cond_broadcast(&proxy->workers_done);
    pthread_mutex_unlock(&proxy->lock);
    return NULL;
}

static void signal_stop(int sig) {
    (void)sig;
    stopping = 1;
    if (listener_global >= 0) shutdown(listener_global, SHUT_RDWR);
}

static char* default_socket_path(void) {
    const char* root = getenv("MOIRAI_PATH");
    const char* suite = getenv("MYTH_OF_ER_HOME");
    const char* home = getenv("HOME");
    Buf path = {0};
    if (root && *root) buf_printf(&path, "%s/run/moirai.sock", root);
    else if (suite && *suite) buf_printf(&path, "%s/.moirai/run/moirai.sock", suite);
    else buf_printf(&path, "%s/.moirai/run/moirai.sock", home && *home ? home : ".");
    return str_dup_n(path.p, path.n);
}

static int load_config(Proxy* proxy, const char* path) {
    if (!path) return 0;
    size_t n;
    char* text = read_file(path, &n);
    if (!text) return -1;
    JVal* config = json_parse(text, n);
    free(text);
    if (!config || config->type != J_OBJ) {
        json_free(config);
        return -1;
    }
    const JVal* host = json_get(config, "host");
    const JVal* port = json_get(config, "port");
    const JVal* socket = json_get(config, "socket");
    const JVal* token = json_get(config, "auth_token_env");
    const JVal* origins = json_get(config, "allowed_origins");
    const JVal* model = json_get(config, "default_model");
    if (host && host->type == J_STR) snprintf(proxy->host, sizeof proxy->host, "%s", host->str);
    if (port && port->type == J_NUM) proxy->port = (int)port->num;
    if (socket && socket->type == J_STR && strcmp(socket->str, "default"))
        snprintf(proxy->socket_path, sizeof proxy->socket_path, "%s", socket->str);
    const JVal* stateless = json_get(config, "stateless");
    if (stateless && (stateless->type != J_STR ||
                      (strcmp(stateless->str, "managed") && strcmp(stateless->str, "unmanaged")))) {
        json_free(config);
        return -1;
    }
    if (stateless && stateless->type == J_STR)
        proxy->mapping.enabled = strcmp(stateless->str, "unmanaged") != 0;
    const JVal* state = json_get(config, "state");
    if (state && state->type == J_STR) {
        if (!strcmp(state->str, "off")) proxy->mapping.persist = 0;
        else if (!strcmp(state->str, "default")) proxy->mapping.path[0] = 0, proxy->mapping.persist = 1;
        else if (state->str[0]) snprintf(proxy->mapping.path, sizeof proxy->mapping.path, "%s", state->str);
    }
    if (token && token->type == J_STR) proxy->auth_token_env = str_dup_n(token->str, token->len);
    if (model && model->type == J_STR)
        proxy->config_default_model = str_dup_n(model->str, model->len);
    if (origins) {
        if (origins->type != J_ARR) {
            json_free(config);
            return -1;
        }
        proxy->allowed_origins = calloc(origins->count, sizeof *proxy->allowed_origins);
        if (!proxy->allowed_origins) {
            json_free(config);
            return -1;
        }
        for (size_t i = 0; i < origins->count; i++) {
            const JVal* origin = origins->items[i];
            if (origin->type != J_STR) {
                json_free(config);
                return -1;
            }
            proxy->allowed_origins[i] = str_dup_n(origin->str, origin->len);
            proxy->n_origins++;
        }
    }
    json_free(config);
    return 0;
}

int main(int argc, char** argv) {
    Proxy proxy;
    memset(&proxy, 0, sizeof proxy);
    strcpy(proxy.host, "127.0.0.1");
    proxy.port = 8888;
    proxy.mapping.enabled = 1;
    proxy.mapping.persist = 1;
    proxy.mapping.limit = 1024;
    pthread_mutex_init(&proxy.lock, NULL);
    pthread_cond_init(&proxy.workers_done, NULL);
    char* path = default_socket_path();
    snprintf(proxy.socket_path, sizeof proxy.socket_path, "%s", path);
    free(path);
    const char* config = NULL;
    int explicit_origins = 0;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--config") && i + 1 < argc) config = argv[++i];
    if (config && load_config(&proxy, config)) {
        fprintf(stderr, "moirai-proxy: cannot read configuration %s\n", config);
        return 1;
    }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--socket") && i + 1 < argc) snprintf(proxy.socket_path, sizeof proxy.socket_path, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) snprintf(proxy.host, sizeof proxy.host, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) proxy.port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auth-token-env") && i + 1 < argc) {
            free(proxy.auth_token_env);
            proxy.auth_token_env = str_dup_n(argv[i + 1], strlen(argv[i + 1])), i++;
        }
        else if (!strcmp(argv[i], "--allowed-origin") && i + 1 < argc) {
            if (!explicit_origins) {
                for (size_t j = 0; j < proxy.n_origins; j++) free(proxy.allowed_origins[j]);
                free(proxy.allowed_origins);
                proxy.allowed_origins = NULL;
                proxy.n_origins = 0;
                explicit_origins = 1;
            }
            proxy.allowed_origins = realloc(proxy.allowed_origins,
                                            (proxy.n_origins + 1) * sizeof *proxy.allowed_origins);
            proxy.allowed_origins[proxy.n_origins++] = str_dup_n(argv[i + 1], strlen(argv[i + 1]));
            i++;
        } else if (!strcmp(argv[i], "--config") && i + 1 < argc) i++;
        else if (!strcmp(argv[i], "--stateless")) {
            if (i + 1 >= argc ||
                (strcmp(argv[i + 1], "managed") && strcmp(argv[i + 1], "unmanaged"))) {
                fprintf(stderr, "moirai-proxy: --stateless is managed or unmanaged\n");
                return 2;
            }
            proxy.mapping.enabled = !strcmp(argv[i + 1], "managed");
            i++;
        } else if (!strcmp(argv[i], "--state") && i + 1 < argc) {
            if (!strcmp(argv[++i], "off")) proxy.mapping.persist = 0;
            else snprintf(proxy.mapping.path, sizeof proxy.mapping.path, "%s", argv[i]), proxy.mapping.persist = 1;
        } else if (!strcmp(argv[i], "--reasoning") && i + 1 < argc) {
            if (!strcmp(argv[i + 1], "field")) proxy.reasoning_field = 1;
            else if (strcmp(argv[i + 1], "think")) {
                fprintf(stderr, "moirai-proxy: --reasoning is think or field\n");
                return 2;
            }
            i++;
        } else if (!strcmp(argv[i], "--help")) {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (proxy.port < 1 || proxy.port > 65535) {
        fprintf(stderr, "moirai-proxy: the port is a number from 1 to 65535\n");
        return 2;
    }
    if (proxy.mapping.enabled && proxy.mapping.persist && !proxy.mapping.path[0]) {
        char* slash = strrchr(proxy.socket_path, '/');
        if (slash)
            snprintf(proxy.mapping.path, sizeof proxy.mapping.path, "%.*s/proxy-mapping.json",
                     (int)(slash - proxy.socket_path), proxy.socket_path);
    }
    mapping_load(&proxy);
    int non_loopback = strcmp(proxy.host, "127.0.0.1") && strcmp(proxy.host, "::1") &&
                       strcmp(proxy.host, "localhost");
    if (non_loopback && (!proxy.auth_token_env || !proxy.n_origins)) {
        fprintf(stderr, "moirai-proxy: a non-loopback host requires an auth token and allowed origins\n");
        return 2;
    }

    int listener = socket(strchr(proxy.host, ':') ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        perror("moirai-proxy: socket");
        return 1;
    }
    int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    if (strchr(proxy.host, ':')) {
        struct sockaddr_in6 address = {0};
        address.sin6_family = AF_INET6;
        address.sin6_port = htons((uint16_t)proxy.port);
        if (inet_pton(AF_INET6, proxy.host, &address.sin6_addr) != 1 ||
            bind(listener, (struct sockaddr*)&address, sizeof address)) {
            perror("moirai-proxy: cannot listen");
            close(listener);
            return 1;
        }
    } else {
        struct sockaddr_in address = {0};
        address.sin_family = AF_INET;
        address.sin_port = htons((uint16_t)proxy.port);
        if (inet_pton(AF_INET, proxy.host, &address.sin_addr) != 1 ||
            bind(listener, (struct sockaddr*)&address, sizeof address)) {
            perror("moirai-proxy: cannot listen");
            fprintf(stderr, "choose another port with --port\n");
            close(listener);
            return 1;
        }
    }
    if (listen(listener, 64)) {
        perror("moirai-proxy: listen");
        close(listener);
        return 1;
    }
    int listener_flags = fcntl(listener, F_GETFL, 0);
    if (listener_flags < 0 || fcntl(listener, F_SETFL, listener_flags | O_NONBLOCK)) {
        perror("moirai-proxy: nonblocking listener");
        close(listener);
        return 1;
    }
    signal(SIGTERM, signal_stop);
    signal(SIGINT, signal_stop);
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "moirai-proxy: listening on http://%s:%d/v1, for the gateway at %s\n",
            proxy.host, proxy.port, proxy.socket_path);
    listener_global = listener;
    while (!stopping) {
        Client* client = calloc(1, sizeof *client);
        if (!client) break;
        client->fd = accept(listener, NULL, NULL);
        client->proxy = &proxy;
        if (client->fd < 0) {
            free(client);
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct timespec delay = {0, 50000000};
                nanosleep(&delay, NULL);
                continue;
            }
            if (!stopping) break;
            continue;
        }
        int client_flags = fcntl(client->fd, F_GETFL, 0);
        if (client_flags < 0 || fcntl(client->fd, F_SETFL, client_flags & ~O_NONBLOCK)) {
            perror("moirai-proxy: configure client socket");
            close(client->fd);
            free(client);
            continue;
        }
        struct timeval timeout = {5, 0};
        if (setsockopt(client->fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout)) {
            perror("moirai-proxy: configure client timeout");
            close(client->fd);
            free(client);
            continue;
        }
        pthread_t thread;
        pthread_mutex_lock(&proxy.lock);
        proxy.workers++;
        pthread_mutex_unlock(&proxy.lock);
        if (pthread_create(&thread, NULL, handle_client, client)) {
            close(client->fd);
            free(client);
            pthread_mutex_lock(&proxy.lock);
            proxy.workers--;
            if (!proxy.workers) pthread_cond_broadcast(&proxy.workers_done);
            pthread_mutex_unlock(&proxy.lock);
        } else {
            pthread_detach(thread);
        }
    }
    close(listener);
    pthread_mutex_lock(&proxy.lock);
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 8;
    while (proxy.workers) {
        int rc = pthread_cond_timedwait(&proxy.workers_done, &proxy.lock, &deadline);
        if (rc == ETIMEDOUT) break;
    }
    if (proxy.workers) {
        pthread_mutex_unlock(&proxy.lock);
        _exit(0);    /* process teardown is the safe join for a backend that never drains */
    }
    pthread_mutex_unlock(&proxy.lock);
    free(proxy.auth_token_env);
    free(proxy.config_default_model);
    free(proxy.default_model);
    for (size_t i = 0; i < proxy.n_origins; i++) free(proxy.allowed_origins[i]);
    free(proxy.allowed_origins);
    pthread_cond_destroy(&proxy.workers_done);
    pthread_mutex_destroy(&proxy.lock);
    mapping_free(&proxy);
    return 0;
}
