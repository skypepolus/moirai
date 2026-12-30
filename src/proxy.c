#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <netinet/in.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <CommonCrypto/CommonDigest.h>

#include "buf.h"
#include "ipc.h"
#include "json.h"

extern char** environ;

#define MAX_REQUEST_BYTES (32u << 20)
#define MAX_HEADER_BYTES (64u << 10)
#define MAX_FRAME_BYTES (32u << 20)
#define SESSION_ID_LEN 16
#define USER_STATE_VERSION 1
#define USER_HISTORY_LIMIT 128

typedef struct {
    int enabled;
    int persist;
    char path[PATH_MAX];
    char user_path[PATH_MAX];
    size_t limit;
} Mapping;

typedef struct {
    char socket_path[sizeof(((struct sockaddr_un*)0)->sun_path)];
    char host[256];
    int port;
    char* auth_token_env;
    char** allowed_origins;
    size_t n_origins;
    char* config_default_model;
    Mapping mapping;
    int reasoning_field;
} Proxy;

static volatile sig_atomic_t stopping;
static int listener_global = -1;

static void usage(const char* program) {
    fprintf(stderr,
            "usage: %s [--socket PATH] [--host ADDR] [--port N] [--config FILE]\n"
            "          [--auth-token-env VAR] [--allowed-origin ORIGIN]\n"
            "          [--stateless managed|unmanaged] [--state FILE|off]\n"
            "          [--reasoning think|field]\n"
            "\nThe C proxy supports explicit moirai_session_id requests, stateless\n"
            "managed transcript mapping (with FILE.users suffix state), and\n"
            "stateless unmanaged requests.\n", program);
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

static int mapping_save_locked(Proxy* proxy) {
    Mapping* mapping = &proxy->mapping;
    ProxyIpc* shared = ipc_proxy();
    if (!mapping->enabled || !mapping->persist || !mapping->path[0] || !shared) return 0;
    Buf state = {0};
    buf_puts(&state, "{\"version\":1,\"opened\":");
    if (shared->opened[0]) json_put_str(&state, shared->opened);
    else buf_puts(&state, "null");
    buf_puts(&state, ",\"known\":[");
    int comma = 0;
    for (uint32_t index = 0; index < shared->known_count; index++) {
        IpcProxyKnown* item = &shared->known[index];
        if (!item->used) continue;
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
        if (!shared->warned) {
            fprintf(stderr, "moirai-proxy: cannot keep its state in %s: %s\n",
                    mapping->path, strerror(errno));
            shared->warned = 1;
        }
    }
    buf_free(&state);
    return ok ? 0 : -1;
}

static void mapping_load(Proxy* proxy) {
    Mapping* mapping = &proxy->mapping;
    ProxyIpc* shared = ipc_proxy();
    if (!mapping->enabled || !mapping->persist || !mapping->path[0] || !shared) return;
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
        snprintf(shared->opened, sizeof shared->opened, "%s", opened->str);
    const JVal* known = json_get(state, "known");
    for (size_t i = 0; known && known->type == J_ARR && i < known->count; i++) {
        const JVal* row = known->items[i];
        if (!row || row->type != J_ARR || row->count != 3) continue;
        const JVal* key = row->items[0], *conversation = row->items[1], *messages = row->items[2];
        if (!key || key->type != J_STR || !valid_hex_key(key->str, key->len) || !conversation ||
            conversation->type != J_STR || !valid_session(conversation->str) ||
            !strcmp(conversation->str, "new") || !messages || messages->type != J_NUM ||
            messages->num < 0) continue;
        if (shared->known_count >= IPC_PROXY_MAPPINGS ||
            shared->known_count >= mapping->limit) break;
        IpcProxyKnown* item = &shared->known[shared->known_count];
        memset(item, 0, sizeof *item);
        item->used = 1;
        memcpy(item->key, key->str, 64);
        snprintf(item->conversation, sizeof item->conversation, "%s", conversation->str);
        item->messages = (int)messages->num;
        shared->known_count++;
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

typedef struct {
    size_t count;
    char values[USER_HISTORY_LIMIT][65];
} UserSequence;

typedef struct {
    char conversation[SESSION_ID_LEN + 1];
    char model[256];
    int messages;
    UserSequence users;
} UserRecord;

static int user_warning_emitted;

static void user_state_warning(const char* message) {
    if (user_warning_emitted) return;
    fprintf(stderr, "moirai-proxy: cannot use truncated-transcript state: %s\n", message);
    user_warning_emitted = 1;
}

static int user_state_path(char out[PATH_MAX], const char* directory, const char* name) {
    int written = snprintf(out, PATH_MAX, "%s/%s", directory, name);
    return written > 0 && written < PATH_MAX ? 0 : -1;
}

static int ensure_user_directory(Proxy* proxy) {
    Mapping* mapping = &proxy->mapping;
    if (!mapping->enabled || !mapping->persist || !mapping->user_path[0]) return -1;
    if (mkdir(mapping->user_path, 0700) && errno != EEXIST) return -1;
    struct stat info;
    if (lstat(mapping->user_path, &info) ||
        !S_ISDIR(info.st_mode) || info.st_uid != getuid() ||
        (info.st_mode & 077)) return -1;
    return 0;
}

static int user_lock(const char* path, int operation) {
    int fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (fchmod(fd, 0600)) {
        close(fd);
        return -1;
    }
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_uid != getuid() ||
        (info.st_mode & 077)) {
        close(fd);
        errno = EACCES;
        return -1;
    }
    while (flock(fd, operation)) {
        if (errno != EINTR) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

static void user_unlock(int fd) {
    if (fd >= 0) close(fd);
}

static int user_fingerprint(const JVal* message, char out[65]) {
    if (!streq(json_get(message, "role"), "user")) return 0;
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    feed_native_message(&hash, message);
    fingerprint_key(&hash, out);
    return 1;
}

static void user_sequence_append(UserSequence* sequence, const char* value) {
    if (sequence->count == USER_HISTORY_LIMIT) {
        memmove(&sequence->values[0], &sequence->values[1],
                (USER_HISTORY_LIMIT - 1) * sizeof sequence->values[0]);
        sequence->count--;
    }
    snprintf(sequence->values[sequence->count++], 65, "%s", value);
}

static void user_sequence_from_history(const JVal* history, UserSequence* sequence) {
    memset(sequence, 0, sizeof *sequence);
    for (size_t i = 0; history && history->type == J_ARR && i < history->count; i++) {
        char value[65];
        if (user_fingerprint(history->items[i], value))
            user_sequence_append(sequence, value);
    }
}

static int user_record_read(const char* path, const char* conversation, UserRecord* out) {
    struct stat info;
    if (lstat(path, &info)) return 0;
    if (!S_ISREG(info.st_mode) || info.st_uid != getuid() || (info.st_mode & 077)) {
        errno = EACCES;
        return -1;
    }
    size_t length;
    char* text = read_file(path, &length);
    if (!text) return 0;
    JVal* record = json_parse(text, length);
    free(text);
    const JVal* version = json_get(record, "version");
    const JVal* stored_conversation = json_get(record, "conversation");
    const JVal* model = json_get(record, "model");
    const JVal* messages = json_get(record, "messages");
    const JVal* users = json_get(record, "users");
    int valid = record && version && version->type == J_NUM &&
        version->num == USER_STATE_VERSION &&
        streq(stored_conversation, conversation) &&
        model && model->type == J_STR && model->len < sizeof out->model &&
        messages && messages->type == J_NUM && messages->num >= 0 &&
        messages->num <= INT_MAX && messages->num == (int)messages->num &&
        users && users->type == J_ARR && users->count <= USER_HISTORY_LIMIT;
    if (valid) {
        memset(out, 0, sizeof *out);
        snprintf(out->conversation, sizeof out->conversation, "%s", conversation);
        snprintf(out->model, sizeof out->model, "%.*s", (int)model->len, model->str);
        out->messages = (int)messages->num;
        for (size_t i = 0; i < users->count; i++) {
            const JVal* item = users->items[i];
            if (!item || item->type != J_STR || !valid_hex_key(item->str, item->len)) {
                valid = 0;
                break;
            }
            memcpy(out->users.values[i], item->str, 64);
            out->users.values[i][64] = 0;
        }
        out->users.count = users->count;
    }
    json_free(record);
    return valid ? 1 : -1;
}

static int user_sequence_suffix(const UserRecord* record, const UserSequence* wanted) {
    if (!wanted->count || wanted->count >= record->users.count) return 0;
    for (size_t i = 0; i < wanted->count; i++) {
        size_t stored = record->users.count - wanted->count + i;
        if (strcmp(record->users.values[stored], wanted->values[i])) return 0;
    }
    return 1;
}

static int user_record_load(Proxy* proxy, const char* conversation, UserRecord* out) {
    if (!proxy->mapping.user_path[0]) return 0;
    if (ensure_user_directory(proxy)) {
        user_state_warning(strerror(errno));
        return 0;
    }
    char global[PATH_MAX], session_path[PATH_MAX], session_lock[PATH_MAX], session_record[PATH_MAX];
    if (user_state_path(global, proxy->mapping.user_path, ".lock") ||
        user_state_path(session_path, proxy->mapping.user_path, conversation) ||
        snprintf(session_lock, sizeof session_lock, "%s.lock", session_path) >= (int)sizeof session_lock ||
        snprintf(session_record, sizeof session_record, "%s.json", session_path) >= (int)sizeof session_record)
        return 0;
    int global_fd = user_lock(global, LOCK_SH);
    if (global_fd < 0) {
        user_state_warning(strerror(errno));
        return 0;
    }
    int session_fd = user_lock(session_lock, LOCK_SH);
    if (session_fd < 0) {
        user_state_warning(strerror(errno));
        user_unlock(global_fd);
        return 0;
    }
    int result = user_record_read(session_record, conversation, out);
    user_unlock(session_fd);
    user_unlock(global_fd);
    if (result < 0) user_state_warning("an invalid user-history record was ignored");
    return result > 0;
}

static int user_record_suffix(Proxy* proxy, const JVal* history, const char* model, UserRecord* out) {
    UserSequence wanted;
    user_sequence_from_history(history, &wanted);
    if (!wanted.count || !proxy->mapping.user_path[0]) return 0;
    if (ensure_user_directory(proxy)) {
        user_state_warning(strerror(errno));
        return 0;
    }
    char global[PATH_MAX];
    if (user_state_path(global, proxy->mapping.user_path, ".lock")) return 0;
    int global_fd = user_lock(global, LOCK_EX);
    if (global_fd < 0) {
        user_state_warning(strerror(errno));
        return 0;
    }
    DIR* directory = opendir(proxy->mapping.user_path);
    if (!directory) {
        user_state_warning(strerror(errno));
        user_unlock(global_fd);
        return 0;
    }
    int matches = 0;
    for (struct dirent* entry = readdir(directory); entry; entry = readdir(directory)) {
        size_t name_n = strlen(entry->d_name);
        if (name_n != SESSION_ID_LEN + 5 || strcmp(entry->d_name + SESSION_ID_LEN, ".json"))
            continue;
        char conversation[SESSION_ID_LEN + 1];
        memcpy(conversation, entry->d_name, SESSION_ID_LEN);
        conversation[SESSION_ID_LEN] = 0;
        if (!valid_session(conversation) || !strcmp(conversation, "new"))
            continue;
        char session_path[PATH_MAX], session_lock[PATH_MAX], session_record[PATH_MAX];
        if (user_state_path(session_path, proxy->mapping.user_path, conversation) ||
            snprintf(session_lock, sizeof session_lock, "%s.lock", session_path) >= (int)sizeof session_lock ||
            snprintf(session_record, sizeof session_record, "%s.json", session_path) >= (int)sizeof session_record)
            continue;
        int session_fd = user_lock(session_lock, LOCK_SH);
        if (session_fd < 0) {
            user_state_warning(strerror(errno));
            continue;
        }
        UserRecord current;
        memset(&current, 0, sizeof current);
        int result = user_record_read(session_record, conversation, &current);
        user_unlock(session_fd);
        if (result < 0) {
            user_state_warning("an invalid user-history record was ignored");
            continue;
        }
        if (result > 0 && !strcmp(current.model, model) && user_sequence_suffix(&current, &wanted)) {
            if (++matches > 1) break;
            *out = current;
        }
    }
    closedir(directory);
    user_unlock(global_fd);
    return matches == 1;
}

static void user_records_prune(Proxy* proxy) {
    char global[PATH_MAX];
    if (user_state_path(global, proxy->mapping.user_path, ".lock")) return;
    int fd = user_lock(global, LOCK_EX);
    if (fd < 0) return;
    size_t count = 0;
    for (;;) {
        DIR* directory = opendir(proxy->mapping.user_path);
        if (!directory) break;
        char oldest[PATH_MAX] = "";
        struct timespec oldest_time = {0, 0};
        count = 0;
        for (struct dirent* entry = readdir(directory); entry; entry = readdir(directory)) {
            size_t name_n = strlen(entry->d_name);
            if (name_n != SESSION_ID_LEN + 5 || strcmp(entry->d_name + SESSION_ID_LEN, ".json"))
                continue;
            char path[PATH_MAX];
            if (user_state_path(path, proxy->mapping.user_path, entry->d_name)) continue;
            struct stat info;
            if (lstat(path, &info)) continue;
            count++;
            if (!oldest[0] || info.st_mtimespec.tv_sec < oldest_time.tv_sec ||
                (info.st_mtimespec.tv_sec == oldest_time.tv_sec &&
                 info.st_mtimespec.tv_nsec < oldest_time.tv_nsec)) {
                snprintf(oldest, sizeof oldest, "%s", path);
                oldest_time = info.st_mtimespec;
            }
        }
        closedir(directory);
        if (count <= proxy->mapping.limit || !oldest[0]) break;
        char lock[PATH_MAX];
        size_t oldest_n = strlen(oldest);
        if (oldest_n < 5 || snprintf(lock, sizeof lock, "%.*s.lock",
                                    (int)(oldest_n - 5), oldest) >= (int)sizeof lock) break;
        if (unlink(oldest) && errno != ENOENT) break;
        if (unlink(lock) && errno != ENOENT) break;
    }
    user_unlock(fd);
}

static int user_record_save(Proxy* proxy, const char* model, const char* conversation,
                            int messages, const UserSequence* users) {
    if (ensure_user_directory(proxy)) return -1;
    char global[PATH_MAX], session_path[PATH_MAX], session_lock[PATH_MAX], record[PATH_MAX], temporary[PATH_MAX];
    if (user_state_path(global, proxy->mapping.user_path, ".lock") ||
        user_state_path(session_path, proxy->mapping.user_path, conversation) ||
        snprintf(session_lock, sizeof session_lock, "%s.lock", session_path) >= (int)sizeof session_lock ||
        snprintf(record, sizeof record, "%s.json", session_path) >= (int)sizeof record ||
        snprintf(temporary, sizeof temporary, "%s.%ld.tmp", session_path, (long)getpid()) >= (int)sizeof temporary)
        return -1;
    int global_fd = user_lock(global, LOCK_SH);
    if (global_fd < 0) return -1;
    int session_fd = user_lock(session_lock, LOCK_EX);
    if (session_fd < 0) {
        user_unlock(global_fd);
        return -1;
    }
    UserRecord old;
    memset(&old, 0, sizeof old);
    int old_result = user_record_read(record, conversation, &old);
    if (old_result < 0) user_state_warning("an invalid user-history record was replaced");
    if (old_result > 0 && old.messages > messages) {
        user_unlock(session_fd);
        user_unlock(global_fd);
        return 0;
    }
    int created = old_result == 0;
    Buf json = {0};
    buf_puts(&json, "{\"version\":1,\"conversation\":");
    json_put_str(&json, conversation);
    buf_puts(&json, ",\"model\":");
    json_put_str(&json, model);
    buf_printf(&json, ",\"messages\":%d,\"users\":[", messages);
    for (size_t i = 0; i < users->count; i++) {
        if (i) buf_putc(&json, ',');
        json_put_string(&json, users->values[i], 64);
    }
    buf_puts(&json, "]}");
    unlink(temporary);
    int fd = open(temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    int okay = fd >= 0 && fchmod(fd, 0600) == 0 &&
        write_all(fd, json.p, json.n) == 0 && fsync(fd) == 0;
    if (fd >= 0 && close(fd)) okay = 0;
    if (okay && rename(temporary, record)) okay = 0;
    if (okay) {
        int directory = open(proxy->mapping.user_path, O_RDONLY);
        if (directory >= 0) {
            if (fsync(directory)) okay = 0;
            close(directory);
        }
    } else {
        unlink(temporary);
    }
    buf_free(&json);
    user_unlock(session_fd);
    user_unlock(global_fd);
    if (!okay) return -1;
    if (created) user_records_prune(proxy);
    return 0;
}

static IpcProxyKnown* mapping_pop(Proxy* proxy, const char* key) {
    (void)proxy;
    ProxyIpc* shared = ipc_proxy();
    if (!shared) return NULL;
    for (uint32_t i = 0; i < shared->known_count; i++) {
        if (shared->known[i].used && !strcmp(shared->known[i].key, key)) {
            IpcProxyKnown* found = malloc(sizeof *found);
            if (!found) return NULL;
            *found = shared->known[i];
            if (i + 1 < shared->known_count)
                memmove(&shared->known[i], &shared->known[i + 1],
                        (shared->known_count - i - 1) * sizeof shared->known[0]);
            shared->known_count--;
            memset(&shared->known[shared->known_count], 0, sizeof shared->known[0]);
            return found;
        }
    }
    return NULL;
}

static int mapping_running_locked(Proxy* proxy, const char* conversation) {
    (void)proxy;
    ProxyIpc* shared = ipc_proxy();
    if (!shared) return 0;
    for (size_t i = 0; i < shared->n_running; i++)
        if (!strcmp(shared->running[i], conversation)) return 1;
    return 0;
}

static int mapping_generating(Proxy* proxy) {
    (void)proxy;
    if (ipc_lock()) return 0;
    ProxyIpc* shared = ipc_proxy();
    int result = shared && shared->attempts > 1;
    ipc_unlock();
    return result;
}

static void mapping_started(Proxy* proxy, const char* conversation) {
    if (ipc_lock()) return;
    ProxyIpc* shared = ipc_proxy();
    int changed = shared && strcmp(shared->opened, conversation);
    if (!shared) {
        ipc_unlock();
        return;
    }
    snprintf(shared->opened, sizeof shared->opened, "%s", conversation);
    if (!mapping_running_locked(proxy, conversation) &&
        shared->n_running < IPC_PROXY_RUNNING) {
        snprintf(shared->running[shared->n_running],
                 sizeof shared->running[0], "%s", conversation);
        shared->n_running++;
    }
    if (changed) mapping_save_locked(proxy);
    ipc_unlock();
}

static void mapping_finished(Proxy* proxy, const char* conversation) {
    (void)proxy;
    if (ipc_lock()) return;
    ProxyIpc* shared = ipc_proxy();
    if (!shared) {
        ipc_unlock();
        return;
    }
    if (conversation && *conversation) {
        for (size_t i = 0; i < shared->n_running; i++) {
            if (!strcmp(shared->running[i], conversation)) {
                strcpy(shared->running[i], shared->running[shared->n_running - 1]);
                shared->n_running--;
                break;
            }
        }
    }
    if (shared->attempts) shared->attempts--;
    ipc_unlock();
}

static char* mapping_prepare(Proxy* proxy, const char* target) {
    if (ipc_lock()) return NULL;
    ProxyIpc* shared = ipc_proxy();
    if (!shared) {
        ipc_unlock();
        return NULL;
    }
    shared->attempts++;
    char* previous = NULL;
    if (shared->opened[0] &&
        (!target || strcmp(shared->opened, target)) &&
        !mapping_running_locked(proxy, shared->opened)) {
        previous = str_dup_n(shared->opened, strlen(shared->opened));
        shared->opened[0] = 0;
        mapping_save_locked(proxy);
    }
    ipc_unlock();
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
    ProxyIpc* shared = ipc_proxy();
    if (!shared) return;
    free(mapping_pop(proxy, key));
    if (shared->known_count >= IPC_PROXY_MAPPINGS ||
        shared->known_count >= proxy->mapping.limit) {
        shared->known_count = shared->known_count ? shared->known_count - 1 : 0;
        if (shared->known_count)
            memmove(&shared->known[0], &shared->known[1],
                    shared->known_count * sizeof shared->known[0]);
    }
    IpcProxyKnown* item = &shared->known[shared->known_count++];
    memset(item, 0, sizeof *item);
    item->used = 1;
    snprintf(item->key, sizeof item->key, "%s", key);
    snprintf(item->conversation, sizeof item->conversation, "%s", conversation);
    item->messages = messages;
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

static int slash_command_content(const JVal* content) {
    size_t offset = 0;
    if (!content) return 0;
    if (content->type == J_STR) {
        if (content->len < 2 || content->str[0] != '/') return 0;
        for (size_t i = 1; i < content->len; i++)
            if (!isprint((unsigned char)content->str[i])) return 0;
        return 1;
    }
    if (content->type != J_ARR) return 0;
    for (size_t i = 0; i < content->count; i++) {
        const JVal* part = content->items[i];
        if (!part || part->type != J_OBJ || !streq(json_get(part, "type"), "text"))
            return 0;
        const JVal* text = json_get(part, "text");
        if (!text || text->type != J_STR) return 0;
        for (size_t j = 0; j < text->len; j++) {
            unsigned char byte = (unsigned char)text->str[j];
            if (offset == 0 && byte != '/') return 0;
            if (offset && !isprint(byte)) return 0;
            offset++;
        }
    }
    return offset > 1;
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
    ProxyIpc* shared = ipc_proxy();
    if (!shared) return proxy->config_default_model;
    if (ipc_lock()) return proxy->config_default_model;
    if (!shared->default_model[0]) {
        JVal* models = native_unary(proxy, "{\"v\":1,\"op\":\"models\"}");
        const JVal* value = json_get(models, "default");
        if (value && value->type == J_STR && value->len < sizeof shared->default_model)
            snprintf(shared->default_model, sizeof shared->default_model, "%.*s",
                     (int)value->len, value->str);
        json_free(models);
    }
    const char* result = shared->default_model[0] ? shared->default_model :
        proxy->config_default_model;
    size_t length = result ? strlen(result) : 0;
    char* copy = result ? str_dup_n(result, length) : NULL;
    ipc_unlock();
    if (copy) {
        free(proxy->config_default_model);
        proxy->config_default_model = copy;
    }
    return proxy->config_default_model;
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

static void stream_progress(int fd, const JVal* frame) {
    if (!frame || frame->type != J_OBJ) return;
    Buf out = {0};
    int first = 1;
    buf_puts(&out, ": moirai-progress {");
    for (size_t i = 0; i < frame->count; i++) {
        if (strcmp(frame->keys[i], "event") == 0) continue;
        if (!first) buf_putc(&out, ',');
        first = 0;
        json_put_string(&out, frame->keys[i], frame->key_lens[i]);
        buf_putc(&out, ':');
        json_put_value(&out, frame->items[i]);
    }
    buf_puts(&out, "}\n\n");
    write_all(fd, out.p, out.n);
    buf_free(&out);
}

static void response_unknown_command(int fd, const char* origin, Proxy* proxy) {
    static const char body[] =
        "{\"error\":{\"message\":\"unknown command; slash-prefixed prompts are only commands in moirai-chat\","
        "\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"unknown_command\"}}";
    response_text_json(fd, 400, body, origin, proxy, NULL);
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
    const JVal* input = json_get(request_json, "input");
    if (streq(json_get(input, "role"), "user") &&
        slash_command_content(json_get(input, "content"))) {
        response_unknown_command(fd, origin, proxy);
        json_free(request_json);
        buf_free(&request);
        return 0;
    }
    const JVal* model_value = json_get(body, "model");
    const char* model = model_value && model_value->type == J_STR ?
        model_value->str : proxy_default_model(proxy);
    if (!model) model = "unknown";
    Mapping* mapping = &proxy->mapping;
    IpcProxyKnown* found = NULL;
    CC_SHA256_CTX base_hash;
    int mapped = mapping->enabled && !managed;
    const JVal* history = json_get(request_json, "history");
    int tool_results = input && streq(json_get(input, "role"), "tool_results");
    UserSequence history_users;
    user_sequence_from_history(history, &history_users);
    UserRecord continued_record;
    memset(&continued_record, 0, sizeof continued_record);
    int continued = 0;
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
        ipc_lock();
        found = mapping_pop(proxy, session_prefix);
        if (found) mapping_save_locked(proxy);
        ipc_unlock();
        if (found) {
            UserRecord stored;
            if (user_record_load(proxy, found->conversation, &stored) &&
                !strcmp(stored.model, model) && stored.messages == found->messages) {
                continued_record = stored;
                continued = 1;
            }
        } else if (!tool_results && history_users.count &&
                   user_record_suffix(proxy, history, model, &continued_record)) {
            found = calloc(1, sizeof *found);
            if (found) {
                found->used = 1;
                snprintf(found->conversation, sizeof found->conversation, "%s",
                         continued_record.conversation);
                found->messages = continued_record.messages;
                continued = 1;
            }
        }
    }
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
                const JVal* retry = json_get(frame, "retry");
                size_t start = reasoning.n;
                if (retry && retry->boolean && reasoning.n && !proxy->reasoning_field)
                    buf_puts(&reasoning, "</think>\n\n");
                buf_put(&reasoning, text->str, text->len);
                if (stream) {
                    Buf delta = {0};
                    if (proxy->reasoning_field) buf_puts(&delta, "{\"reasoning_content\":");
                    else buf_puts(&delta, "{\"content\":");
                    json_put_string(&delta, reasoning.p + start, reasoning.n - start);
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
        } else if (streq(event, "progress")) {
            if (stream) stream_progress(fd, frame);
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
        ipc_lock();
        mapping_remember(proxy, key, session, end_messages);
        ipc_unlock();
        UserSequence final_users;
        if (continued && !strcmp(continued_record.conversation, session))
            final_users = continued_record.users;
        else
            final_users = history_users;
        char user[65];
        if (user_fingerprint(input, user)) user_sequence_append(&final_users, user);
        if (user_record_save(proxy, model, session, end_messages, &final_users))
            user_state_warning(strerror(errno));
    }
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

static int handle_client(int fd, Proxy* proxy) {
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
    return 0;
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

static int spawn_client(const char* executable, const char* ipc_path, int fd,
                        int argc, char** argv, pid_t* pid) {
    char** arguments = calloc((size_t)argc + 3, sizeof *arguments);
    if (!arguments) return -1;
    arguments[0] = "er-proxy-client";
    arguments[1] = "__moirai-proxy-client";
    arguments[2] = (char*)ipc_path;
    for (int i = 1; i < argc; i++) arguments[i + 2] = argv[i];
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    int rc = posix_spawn_file_actions_init(&actions);
    if (!rc) rc = posix_spawnattr_init(&attributes);
    if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fd, 3);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (!rc) rc = posix_spawn_file_actions_addinherit_np(&actions, 3);
    if (!rc) rc = posix_spawn_file_actions_addinherit_np(&actions, STDIN_FILENO);
    if (!rc) rc = posix_spawn_file_actions_addinherit_np(&actions, STDOUT_FILENO);
    if (!rc) rc = posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO);
#pragma clang diagnostic pop
    if (!rc && fd != 3) rc = posix_spawn_file_actions_addclose(&actions, fd);
    if (!rc) rc = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_CLOEXEC_DEFAULT);
    if (!rc) rc = posix_spawn(pid, executable, &actions, &attributes, arguments, environ);
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    free(arguments);
    if (rc) {
        errno = rc;
        return -1;
    }
    return 0;
}

static void free_proxy(Proxy* proxy) {
    free(proxy->auth_token_env);
    free(proxy->config_default_model);
    for (size_t i = 0; i < proxy->n_origins; i++) free(proxy->allowed_origins[i]);
    free(proxy->allowed_origins);
}

int main(int argc, char** argv) {
    int worker = argc >= 3 && !strcmp(argv[1], "__moirai-proxy-client");
    const char* ipc_path = worker ? argv[2] : NULL;
    int argument_start = worker ? 3 : 1;
    Proxy proxy;
    memset(&proxy, 0, sizeof proxy);
    strcpy(proxy.host, "127.0.0.1");
    proxy.port = 8888;
    proxy.mapping.enabled = 1;
    proxy.mapping.persist = 1;
    proxy.mapping.limit = 1024;
    char* path = default_socket_path();
    snprintf(proxy.socket_path, sizeof proxy.socket_path, "%s", path);
    free(path);
    const char* config = NULL;
    int explicit_origins = 0;
    for (int i = argument_start; i < argc; i++)
        if (!strcmp(argv[i], "--config") && i + 1 < argc) config = argv[++i];
    if (config && load_config(&proxy, config)) {
        fprintf(stderr, "moirai-proxy: cannot read configuration %s\n", config);
        return 1;
    }
    for (int i = argument_start; i < argc; i++) {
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
    if (proxy.mapping.enabled && proxy.mapping.persist && proxy.mapping.path[0] &&
        snprintf(proxy.mapping.user_path, sizeof proxy.mapping.user_path, "%s.users",
                 proxy.mapping.path) >= (int)sizeof proxy.mapping.user_path) {
        fprintf(stderr, "moirai-proxy: truncated-transcript state path is too long\n");
        free_proxy(&proxy);
        return 2;
    }
    int non_loopback = strcmp(proxy.host, "127.0.0.1") && strcmp(proxy.host, "::1") &&
                       strcmp(proxy.host, "localhost");
    if (non_loopback && (!proxy.auth_token_env || !proxy.n_origins)) {
        fprintf(stderr, "moirai-proxy: a non-loopback host requires an auth token and allowed origins\n");
        return 2;
    }
    if (worker) {
        if (ipc_proxy_open(ipc_path)) {
            fprintf(stderr, "moirai-proxy: cannot attach shared state %s\n", ipc_path);
            free_proxy(&proxy);
            return 1;
        }
        int result = handle_client(3, &proxy);
        ipc_close();
        free_proxy(&proxy);
        return result;
    }
    char owned_ipc[PATH_MAX];
    if (snprintf(owned_ipc, sizeof owned_ipc, "%s.proxy-ipc",
                 proxy.mapping.enabled && proxy.mapping.path[0] ?
                 proxy.mapping.path : proxy.socket_path) >= (int)sizeof owned_ipc) {
        fprintf(stderr, "moirai-proxy: shared-state path is too long\n");
        free_proxy(&proxy);
        return 1;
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
    if (listen(listener, IPC_WORKERS)) {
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
    unlink(owned_ipc);
    if (ipc_proxy_create(owned_ipc, (uint32_t)proxy.mapping.limit)) {
        fprintf(stderr, "moirai-proxy: cannot create shared state %s: %s\n",
                owned_ipc, strerror(errno));
        close(listener);
        free_proxy(&proxy);
        return 1;
    }
    ipc_lock();
    mapping_load(&proxy);
    ipc_unlock();
    signal(SIGTERM, signal_stop);
    signal(SIGINT, signal_stop);
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "moirai-proxy: listening on http://%s:%d/v1, for the gateway at %s\n",
            proxy.host, proxy.port, proxy.socket_path);
    listener_global = listener;
    char executable[PATH_MAX];
    uint32_t executable_size = sizeof executable;
    if (_NSGetExecutablePath(executable, &executable_size)) {
        fprintf(stderr, "moirai-proxy: cannot locate the multicall executable\n");
        close(listener);
        ipc_close();
        unlink(owned_ipc);
        free_proxy(&proxy);
        return 1;
    }
    pid_t workers[IPC_WORKERS] = {0};
    while (!stopping) {
        for (size_t i = 0; i < IPC_WORKERS; i++) {
            if (!workers[i]) continue;
            int status;
            pid_t done = waitpid(workers[i], &status, WNOHANG);
            if (done == workers[i]) {
                workers[i] = 0;
                ipc_lock();
                if (ipc_proxy()->workers) ipc_proxy()->workers--;
                ipc_unlock();
            }
        }
        int client = accept(listener, NULL, NULL);
        if (client < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct timespec delay = {0, 50000000};
                nanosleep(&delay, NULL);
                continue;
            }
            if (!stopping) break;
            continue;
        }
        int client_flags = fcntl(client, F_GETFL, 0);
        if (client_flags < 0 || fcntl(client, F_SETFL, client_flags & ~O_NONBLOCK)) {
            perror("moirai-proxy: configure client socket");
            close(client);
            continue;
        }
        struct timeval timeout = {5, 0};
        if (setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout)) {
            perror("moirai-proxy: configure client timeout");
            close(client);
            continue;
        }
        size_t slot = IPC_WORKERS;
        for (size_t i = 0; i < IPC_WORKERS; i++) {
            if (!workers[i]) {
                slot = i;
                break;
            }
        }
        if (slot == IPC_WORKERS) {
            close(client);
            continue;
        }
        pid_t child = -1;
        if (spawn_client(executable, owned_ipc, client, argc, argv, &child)) {
            perror("moirai-proxy: cannot spawn client worker");
            close(client);
            continue;
        }
        close(client);
        workers[slot] = child;
        ipc_lock();
        ipc_proxy()->workers++;
        if (ipc_proxy()->workers > ipc_proxy()->worker_peak)
            ipc_proxy()->worker_peak = ipc_proxy()->workers;
        ipc_unlock();
    }
    close(listener);
    ipc_lock();
    ipc_proxy()->stop = 1;
    ipc_unlock();
    time_t deadline = time(NULL) + 8;
    size_t live = 1;
    while (live && time(NULL) < deadline) {
        live = 0;
        for (size_t i = 0; i < IPC_WORKERS; i++) {
            if (!workers[i]) continue;
            int status;
            pid_t done = waitpid(workers[i], &status, WNOHANG);
            if (done == workers[i]) {
                workers[i] = 0;
            } else {
                live++;
            }
        }
        if (live) nanosleep(&(struct timespec){0, 50000000}, NULL);
    }
    for (size_t i = 0; i < IPC_WORKERS; i++) {
        if (!workers[i]) continue;
        kill(workers[i], SIGTERM);
        time_t worker_deadline = time(NULL) + 1;
        pid_t done = 0;
        while (done == 0 && time(NULL) < worker_deadline) {
            done = waitpid(workers[i], NULL, WNOHANG);
            if (done == 0) nanosleep(&(struct timespec){0, 50000000}, NULL);
        }
        if (!done || done < 0) {
            kill(workers[i], SIGKILL);
            while (waitpid(workers[i], NULL, 0) < 0 && errno == EINTR) {}
        }
    }
    ipc_close();
    unlink(owned_ipc);
    free_proxy(&proxy);
    return 0;
}
