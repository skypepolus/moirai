#include "conversations.h"

#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "history.h"
#include "json.h"

#define TITLE_CHARACTERS 60

typedef struct {
    double modified;
    char id[17];
} Found;

static int hex_id(const char* name, int lower_ok) {
    if (strlen(name) != 16) return 0;
    for (int i = 0; i < 16; i++) {
        char ch = name[i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F') || (lower_ok && ch >= 'a' && ch <= 'f'))) return 0;
    }
    return 1;
}

static double modified_time(const struct stat* info) {
    return (double)info->st_mtimespec.tv_sec + (double)info->st_mtimespec.tv_nsec / 1e9;
}

/* Newest first; the larger ID first among equal times (what sorting (time, ID) pairs in reverse gives). */
static int newer_first(const void* a, const void* b) {
    const Found* x = a;
    const Found* y = b;
    if (x->modified != y->modified) return x->modified < y->modified ? 1 : -1;
    return strcmp(y->id, x->id);
}

size_t conversations_limit(const char* text) {
    if (!text) return CONVERSATIONS_DEFAULT_LIMIT;
    char* end;
    long number = strtol(text, &end, 10);
    if (end == text) return CONVERSATIONS_DEFAULT_LIMIT;
    if (number < 1) return 1;
    return number > CONVERSATIONS_MAX_LIMIT ? CONVERSATIONS_MAX_LIMIT : (size_t)number;
}

static void put_title(Buf* out, const JVal* record) {
    const JVal* title = json_get(record, "title");
    if (title && title->type == J_STR && title->len) {
        json_put_string(out, title->str, title->len);
        return;
    }
    const JVal* messages = json_get(record, "messages");
    for (size_t i = 0; i < messages->count; i++) {
        const JVal* role = json_get(messages->items[i], "role");
        if (strcmp(role->str, "user")) continue;
        const JVal* content = json_get(messages->items[i], "content");
        /* White space runs become one space; the text is cut after TITLE_CHARACTERS characters. */
        Buf text = {0};
        size_t characters = 0;
        int pending_space = 0;
        for (const unsigned char* p = (const unsigned char*)content->str; *p && characters < TITLE_CHARACTERS;) {
            if (isspace(*p)) {
                pending_space = text.n != 0;
                p++;
                continue;
            }
            if (pending_space) {
                buf_putc(&text, ' ');
                characters++;
                pending_space = 0;
                if (characters == TITLE_CHARACTERS) break;
            }
            size_t length = *p < 0x80 ? 1 : *p >= 0xF0 ? 4 : *p >= 0xE0 ? 3 : 2;
            buf_put(&text, (const char*)p, length);
            characters++;
            p += length;
        }
        json_put_string(out, text.p ? text.p : "", text.n);
        buf_free(&text);
        return;
    }
    buf_puts(out, "\"\"");
}

static void put_model(Buf* out, const JVal* record) {
    const JVal* links = json_get(record, "links");
    const char* model = "";
    size_t model_n = 0;
    for (size_t i = links->count; i-- > 0;) {
        const JVal* identity = json_get(links->items[i], "identity");
        const JVal* name = identity ? json_get(identity, "model") : NULL;
        if (name && name->type == J_STR) {
            model = name->str;
            model_n = name->len;
            break;
        }
    }
    json_put_string(out, model, model_n);
}

static JVal* read_record(const char* root, const char* id, double* modified) {
    char directory[1536], path[1600];
    snprintf(directory, sizeof directory, "%s/%s", root, id);
    snprintf(path, sizeof path, "%s/conversation.json", directory);
    struct stat info;
    if (stat(path, &info) != 0) return NULL;
    JVal* record = history_read_conversation(directory, id);
    if (record && modified) *modified = modified_time(&info);
    return record;
}

void conversations_list(const char* ownership_root, size_t limit, const char* active, Buf* out) {
    Found* found = NULL;
    size_t n = 0, capacity = 0;
    DIR* directory = opendir(ownership_root);
    for (struct dirent* entry; directory && (entry = readdir(directory));) {
        if (!hex_id(entry->d_name, 0)) continue;
        char path[1600];
        struct stat info;
        snprintf(path, sizeof path, "%s/%s/conversation.json", ownership_root, entry->d_name);
        if (stat(path, &info) != 0) continue; /* an engine session's owner directory, or a conversation never saved */
        if (n == capacity) {
            capacity = capacity ? capacity * 2 : 256;
            found = realloc(found, capacity * sizeof *found);
        }
        found[n].modified = modified_time(&info);
        memcpy(found[n].id, entry->d_name, 17);
        n++;
    }
    if (directory) closedir(directory);
    if (n) qsort(found, n, sizeof *found, newer_first);
    buf_puts(out, "{\"conversations\":[");
    size_t written = 0;
    for (size_t i = 0; i < n && written < limit; i++) {
        double modified = 0;
        JVal* record = read_record(ownership_root, found[i].id, &modified);
        if (!record) continue;
        if (written++) buf_putc(out, ',');
        buf_puts(out, "{\"id\":");
        json_put_string(out, found[i].id, 16);
        buf_puts(out, ",\"title\":");
        put_title(out, record);
        buf_puts(out, ",\"model\":");
        put_model(out, record);
        const JVal* status = json_get(record, "status");
        buf_printf(out, ",\"messages\":%zu,\"modified\":%.6f,\"status\":", json_get(record, "messages")->count, modified);
        json_put_string(out, status->str, status->len);
        buf_printf(out, ",\"active\":%s}", active && !strcmp(active, found[i].id) ? "true" : "false");
        json_free(record);
    }
    buf_puts(out, "]}");
    free(found);
}

int conversations_get(const char* ownership_root, const char* id, const char* active, Buf* out) {
    if (!hex_id(id, 1)) return 0;
    char upper[17];
    for (int i = 0; i < 16; i++) upper[i] = (char)toupper((unsigned char)id[i]);
    upper[16] = '\0';
    double modified = 0;
    JVal* record = read_record(ownership_root, upper, &modified);
    if (!record) return 0;
    const JVal* title = json_get(record, "title");
    const JVal* status = json_get(record, "status");
    const JVal* messages = json_get(record, "messages");
    buf_puts(out, "{\"id\":");
    json_put_string(out, upper, 16);
    buf_puts(out, ",\"title\":");
    if (title->type == J_STR) json_put_string(out, title->str, title->len);
    else buf_puts(out, "null");
    buf_puts(out, ",\"model\":");
    put_model(out, record);
    buf_puts(out, ",\"status\":");
    json_put_string(out, status->str, status->len);
    buf_printf(out, ",\"active\":%s,\"modified\":%.6f,\"messages\":[", active && !strcmp(active, upper) ? "true" : "false",
               modified);
    for (size_t i = 0; i < messages->count; i++) {
        const JVal* role = json_get(messages->items[i], "role");
        const JVal* content = json_get(messages->items[i], "content");
        if (i) buf_putc(out, ',');
        buf_puts(out, "{\"role\":");
        json_put_string(out, role->str, role->len);
        buf_puts(out, ",\"content\":");
        json_put_string(out, content->str, content->len);
        buf_putc(out, '}');
    }
    buf_puts(out, "]}");
    json_free(record);
    return 1;
}
