#include "conversation_fork.h"

#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "history.h"
#include "json.h"
#include "session_id.h"
#include "sqlite3.h"

enum {
    META_SIZE = 296,
    MAMBA_HEADER_SIZE = 80,
    GRANITE_HEADER_SIZE = 64,
    RWKV2_HEADER_SIZE = 144,
    RWKV3_HEADER_SIZE = 152
};

typedef struct {
    int fd;
} Lock;

typedef struct {
    int present;
    int kind;
    const JVal* link;
    const JVal* identity;
    char engine_directory[1100];
    char owner_directory[1100];
    unsigned char metadata[META_SIZE];
    uint64_t start, end;
    uint32_t epoch;
    Lock owner_lock, context_lock, backend_lock;
} State;

enum {
    STATE_NONE = 0,
    STATE_QWEN,
    STATE_MUSE,
    STATE_RWKV,
    STATE_GRANITE
};

static void explain(char* out, size_t size, const char* format, ...) {
    if (!out || !size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(out, size, format, arguments);
    va_end(arguments);
}

static int pathf(char* out, size_t size, const char* format, ...) {
    va_list arguments;
    va_start(arguments, format);
    int result = vsnprintf(out, size, format, arguments);
    va_end(arguments);
    if (result < 0 || (size_t)result >= size) {
        errno = ENAMETOOLONG;
        return -1;
    }
    return 0;
}

static uint32_t u32(const void* bytes, size_t offset) {
    const unsigned char* p = (const unsigned char*)bytes + offset;
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t u64(const void* bytes, size_t offset) {
    return (uint64_t)u32(bytes, offset) |
           (uint64_t)u32(bytes, offset + 4) << 32;
}

static void put_u64(unsigned char* bytes, size_t offset, uint64_t value) {
    for (unsigned i = 0; i < 8; i++)
        bytes[offset + i] = (unsigned char)(value >> (i * 8));
}

static uint64_t parse_id(const char* id) {
    return strtoull(id, NULL, 16);
}

static int valid_id(const char* id) {
    if (!id || strlen(id) != SESSION_ID_LEN) return 0;
    for (size_t i = 0; i < SESSION_ID_LEN; i++)
        if (!isxdigit((unsigned char)id[i])) return 0;
    return 1;
}

static void upper_id(char* out, const char* id) {
    for (size_t i = 0; i < SESSION_ID_LEN; i++)
        out[i] = (char)toupper((unsigned char)id[i]);
    out[SESSION_ID_LEN] = '\0';
}

static int private_directory(const char* path) {
    struct stat info;
    if (lstat(path, &info) || !S_ISDIR(info.st_mode) ||
        S_ISLNK(info.st_mode) || info.st_uid != geteuid() ||
        (info.st_mode & 077)) {
        errno = errno ? errno : EACCES;
        return -1;
    }
    return 0;
}

static int lock_path(const char* path, Lock* lock, int optional) {
    lock->fd = -1;
    int fd = open(path, O_RDWR | O_NOFOLLOW);
    if (fd < 0) {
        if (optional && errno == ENOENT) return 0;
        return -1;
    }
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077)) {
        close(fd);
        errno = EACCES;
        return -1;
    }
    if (flock(fd, LOCK_EX | LOCK_NB)) {
        close(fd);
        return -1;
    }
    lock->fd = fd;
    return 0;
}

static void unlock(Lock* lock) {
    if (lock && lock->fd >= 0) close(lock->fd);
    if (lock) lock->fd = -1;
}

static void unlock_state(State* state) {
    unlock(&state->owner_lock);
    unlock(&state->context_lock);
    unlock(&state->backend_lock);
}

static int read_file(const char* path, Buf* out, off_t maximum) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -1;
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077) ||
        info.st_size < 0 || (maximum && info.st_size > maximum)) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    char block[16384];
    int result = 0;
    for (;;) {
        ssize_t got = read(fd, block, sizeof block);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            if (got < 0) result = -1;
            break;
        }
        buf_put(out, block, (size_t)got);
    }
    if (close(fd) && !result) result = -1;
    return result;
}

static JVal* read_json(const char* path, off_t maximum) {
    Buf text = {0};
    if (read_file(path, &text, maximum)) {
        buf_free(&text);
        return NULL;
    }
    JVal* result = text.p ? json_parse(text.p, text.n) : NULL;
    buf_free(&text);
    return result;
}

static int write_all(int fd, const char* data, size_t size) {
    while (size) {
        ssize_t written = write(fd, data, size);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        data += written;
        size -= (size_t)written;
    }
    return 0;
}

static int sync_directory(const char* path) {
    int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (fd < 0) return -1;
    int result = fsync(fd);
    if (close(fd) && !result) result = -1;
    return result;
}

static int atomic_json(const char* directory, const char* name, const Buf* body) {
    char target[1200], temporary[1232];
    if (pathf(target, sizeof target, "%s/%s", directory, name) ||
        pathf(temporary, sizeof temporary, "%s/.%s.tmp.XXXXXX",
              directory, name)) return -1;
    int fd = mkstemp(temporary);
    if (fd < 0) return -1;
    int result = fchmod(fd, 0600) || write_all(fd, body->p ? body->p : "", body->n)
                 || fsync(fd);
    if (close(fd) && !result) result = -1;
    if (!result && rename(temporary, target)) result = -1;
    if (result) unlink(temporary);
    else if (sync_directory(directory)) result = -1;
    return result;
}

static int private_touch(const char* path) {
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    int result = fchmod(fd, 0600) || fsync(fd);
    if (close(fd) && !result) result = -1;
    return result;
}

static int remove_directory(const char* directory) {
    DIR* dir = opendir(directory);
    if (!dir) return errno == ENOENT ? 0 : -1;
    int fd = dirfd(dir), result = 0;
    for (struct dirent* entry; (entry = readdir(dir));) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        struct stat info;
        if (fstatat(fd, entry->d_name, &info, AT_SYMLINK_NOFOLLOW)) {
            result = -1;
            continue;
        }
        if (S_ISDIR(info.st_mode)) {
            char child[1200];
            if (pathf(child, sizeof child, "%s/%s", directory, entry->d_name) ||
                remove_directory(child)) result = -1;
        } else if (unlinkat(fd, entry->d_name, 0)) {
            result = -1;
        }
    }
    closedir(dir);
    if (rmdir(directory)) result = -1;
    return result;
}

static void discard_staging(
    const char* owner_stage, const char* engine_stage) {
    if (owner_stage && owner_stage[0]) remove_directory(owner_stage);
    if (engine_stage && engine_stage[0]) remove_directory(engine_stage);
}

static int state_kind(const char* style, int granite_42) {
    if (granite_42) return STATE_GRANITE;
    if (style && !strcmp(style, "qwen3_5")) return STATE_QWEN;
    if (style && !strcmp(style, "muse")) return STATE_MUSE;
    if (style && !strcmp(style, "rwkv")) return STATE_RWKV;
    return STATE_NONE;
}

static const char* state_name(int kind) {
    static const char* names[] = {"", "qwen", "muse", "rwkv", "granite"};
    return names[kind];
}

static int messages_digest(const JVal* messages, char out[65]) {
    if (!messages || messages->type != J_ARR) return -1;
    Buf canonical = {0};
    json_put_canonical(&canonical, messages);
    unsigned char sum[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(canonical.p, (CC_LONG)canonical.n, sum);
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof sum; i++) {
        out[2 * i] = hex[sum[i] >> 4];
        out[2 * i + 1] = hex[sum[i] & 15];
    }
    out[64] = '\0';
    buf_free(&canonical);
    return 0;
}

static int socket_absent(const char* directory, const char* name) {
    char path[1200];
    if (pathf(path, sizeof path, "%s/%s", directory, name)) return 0;
    struct stat info;
    if (lstat(path, &info) == 0) return 0;
    return errno == ENOENT;
}

static int complete_link(const JVal* link, const JVal* messages,
                         const char* engine_id) {
    const JVal* id = json_get(link, "id");
    const JVal* revision = json_get(link, "revision");
    const JVal* digest = json_get(link, "digest");
    if (!id || id->type != J_STR || id->len != SESSION_ID_LEN ||
        strcmp(id->str, engine_id) ||
        !revision || revision->type != J_NUM ||
        revision->num != messages->count ||
        !digest || digest->type != J_STR || digest->len != 64) return 0;
    char actual[65];
    if (messages_digest(messages, actual)) return 0;
    return !memcmp(actual, digest->str, 64);
}

static int same_identity(const JVal* identity, const JVal* owner) {
    static const char* fields[] = {"model", "config_hash", "engine_root"};
    for (size_t i = 0; i < sizeof fields / sizeof *fields; i++) {
        const JVal* a = json_get(identity, fields[i]);
        const JVal* b = json_get(owner, fields[i]);
        if (!a || !b || a->type != J_STR || b->type != J_STR ||
            a->len != b->len || memcmp(a->str, b->str, a->len)) return 0;
    }
    return 1;
}

static int checkpoint_file(const char* directory, const char* name,
                           unsigned char* header, size_t header_size,
                           struct stat* info) {
    char path[1200];
    if (pathf(path, sizeof path, "%s/%s", directory, name)) return -1;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -1;
    if (fstat(fd, info) || !S_ISREG(info->st_mode) ||
        info->st_uid != geteuid() || (info->st_mode & 077) ||
        pread(fd, header, header_size, 0) != (ssize_t)header_size) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    return close(fd);
}

static int mamba_state_valid(const char* directory, const State* state,
                             int muse) {
    unsigned char header[MAMBA_HEADER_SIZE];
    struct stat info;
    if (checkpoint_file(directory, "mamba.state", header, sizeof header, &info))
        return 0;
    uint32_t epoch = u32(header, 16);
    uint64_t covers = u64(header, 24);
    uint64_t payload = u64(header, 32) + u64(header, 40);
    int valid = !memcmp(header, "MAMBAST1", 8) &&
                u32(header, 8) == 1 && u32(header, 12) == sizeof header &&
                (u32(header, 20) & 1) &&
                covers > state->start && covers <= state->end &&
                (muse ? epoch == state->epoch : epoch == 0 && state->epoch == 0) &&
                info.st_size == (off_t)(sizeof header + payload);
    return valid;
}

static int rwkv_state_valid(const char* directory, const State* state) {
    unsigned char header[RWKV3_HEADER_SIZE], prefix[16];
    struct stat info;
    char path[1200];
    if (pathf(path, sizeof path, "%s/rwkv.state", directory)) return 0;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return 0;
    int valid = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) &&
                info.st_uid == geteuid() && !(info.st_mode & 077) &&
                pread(fd, prefix, sizeof prefix, 0) == (ssize_t)sizeof prefix;
    size_t size = 0;
    if (valid && !memcmp(prefix, "RWKVST03", 8) &&
        u32(prefix, 8) == 3 && u32(prefix, 12) == RWKV3_HEADER_SIZE) {
        size = RWKV3_HEADER_SIZE;
    } else if (valid && !memcmp(prefix, "RWKVST02", 8) &&
               u32(prefix, 8) == 2 && u32(prefix, 12) == RWKV2_HEADER_SIZE) {
        size = RWKV2_HEADER_SIZE;
    } else valid = 0;
    if (valid &&
        pread(fd, header, size, 0) != (ssize_t)size) valid = 0;
    close(fd);
    if (!valid) return 0;
    uint64_t base = size == RWKV3_HEADER_SIZE ? u64(header, 144) : 0;
    uint64_t payload = u64(header, 112) + u64(header, 120) +
                       u64(header, 128) + u64(header, 136);
    uint64_t seen = u64(header, 16);
    return seen >= base && seen - base == state->end - state->start &&
           u32(header, 44) == state->epoch &&
           info.st_size == (off_t)(size + payload);
}

static int granite_state_valid(const char* directory, const State* state) {
    unsigned char header[GRANITE_HEADER_SIZE];
    struct stat info;
    if (checkpoint_file(directory, "attention.kv",
                        header, sizeof header, &info)) return 0;
    return !memcmp(header, "GRNTUR02", 8) &&
           u32(header, 8) == 2 &&
           u32(header, 12) == sizeof header &&
           u64(header, 16) == state->start &&
           u64(header, 24) == state->end &&
           u32(header, 40) == state->epoch &&
           u32(header, 44) == 1 &&
           info.st_size == (off_t)(sizeof header + u64(header, 48) + 32);
}

static int state_valid(const char* directory, State* state) {
    char history[1200], attention[1200];
    struct stat info;
    if (pathf(history, sizeof history, "%s/history.tokens", directory) ||
        stat(history, &info) || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077) ||
        state->end > (uint64_t)info.st_size / sizeof(uint32_t)) return 0;
    if (state->kind == STATE_RWKV)
        return rwkv_state_valid(directory, state);
    if (state->kind == STATE_GRANITE)
        return granite_state_valid(directory, state);
    if (pathf(attention, sizeof attention, "%s/attention.kv", directory) ||
        stat(attention, &info) || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077)) return 0;
    return mamba_state_valid(directory, state, state->kind == STATE_MUSE);
}

static int read_metadata(const char* directory, const char* source_engine,
                         State* state) {
    char path[1200];
    if (pathf(path, sizeof path, "%s/context.meta", directory)) return -1;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -1;
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077) ||
        info.st_size != META_SIZE ||
        pread(fd, state->metadata, META_SIZE, 0) != META_SIZE) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    close(fd);
    if (memcmp(state->metadata, "MOIRAE01", 8) ||
        u32(state->metadata, 8) != 4 ||
        u32(state->metadata, 12) != META_SIZE ||
        u64(state->metadata, 16) != parse_id(source_engine) ||
        u32(state->metadata, 52) != 0 ||
        u64(state->metadata, 56) != 0 ||
        u32(state->metadata, 64) != 0 ||
        state->metadata[68]) {
        errno = EINVAL;
        return -1;
    }
    state->start = u64(state->metadata, 24);
    state->end = u64(state->metadata, 32);
    state->epoch = u32(state->metadata, 196);
    uint64_t capacity = u64(state->metadata, 40);
    return state->start <= state->end && state->end <= capacity ? 0 : -1;
}

static int clone_file(const char* source, int target, const char* name,
                      int* unavailable) {
    int input = open(source, O_RDONLY | O_NOFOLLOW);
    if (input < 0) return -1;
    struct stat info;
    if (fstat(input, &info) || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077)) {
        close(input);
        errno = EINVAL;
        return -1;
    }
    if (fclonefileat(input, target, name, 0)) {
        int error = errno;
        close(input);
        if (error == ENOTSUP || error == EOPNOTSUPP ||
            error == EXDEV || error == ENOSPC) {
            *unavailable = 1;
            errno = error;
            return 1;
        }
        errno = error;
        return -1;
    }
    if (close(input)) return -1;
    return 0;
}

static void remove_sqlite_file(const char* path) {
    static const char* suffixes[] = {"", "-journal", "-wal", "-shm"};
    for (size_t i = 0; i < sizeof suffixes / sizeof *suffixes; i++) {
        char named[1280];
        if (pathf(named, sizeof named, "%s%s", path, suffixes[i]) == 0)
            unlink(named);
    }
}

static int sqlite_sidecar(const char* path, char* error, size_t error_size) {
    static const char* suffixes[] = {"-journal", "-wal", "-shm"};
    for (size_t i = 0; i < sizeof suffixes / sizeof *suffixes; i++) {
        char named[1280];
        if (pathf(named, sizeof named, "%s%s", path, suffixes[i])) return -1;
        struct stat info;
        if (lstat(named, &info) == 0) {
            snprintf(error, error_size, "active SQLite sidecar %s", suffixes[i] + 1);
            return 1;
        }
        if (errno != ENOENT) {
            snprintf(error, error_size, "cannot inspect SQLite sidecar: %s", strerror(errno));
            return -1;
        }
    }
    return 0;
}

static int sqlite_table(sqlite3* db, const char* name,
                        char* error, size_t error_size) {
    sqlite3_stmt* statement = NULL;
    int rc = sqlite3_prepare_v2(
        db, "SELECT 1 FROM sqlite_master WHERE name = ?", -1, &statement, NULL);
    if (rc != SQLITE_OK) {
        snprintf(error, error_size, "%s", sqlite3_errmsg(db));
        return -1;
    }
    sqlite3_bind_text(statement, 1, name, -1, SQLITE_STATIC);
    rc = sqlite3_step(statement);
    sqlite3_finalize(statement);
    if (rc == SQLITE_ROW) return 0;
    snprintf(error, error_size, "missing %s table", name);
    return -1;
}

static int sqlite_text(sqlite3_stmt* statement, int column, const char* expected) {
    const unsigned char* value = sqlite3_column_text(statement, column);
    return sqlite3_column_type(statement, column) == SQLITE_TEXT &&
           value && !strcmp((const char*)value, expected);
}

static int sync_file(const char* path) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -1;
    int result = fsync(fd);
    if (close(fd) && !result) result = -1;
    return result;
}

static int rekey_history_index(
    const char* path, int vector, const char* source_id,
    const char* target_id, const char* digest, size_t message_count,
    char* error, size_t error_size) {
    sqlite3* db = NULL;
    sqlite3_stmt* statement = NULL;
    int transaction = 0, result = -1;
    if (sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE, NULL) != SQLITE_OK) {
        snprintf(error, error_size, "%s", db ? sqlite3_errmsg(db) : "cannot open SQLite index");
        goto done;
    }
    sqlite3_busy_timeout(db, 1000);
    sqlite3_stmt* mode = NULL;
    if (sqlite3_prepare_v2(db, "PRAGMA journal_mode=DELETE", -1, &mode, NULL) != SQLITE_OK ||
        sqlite3_step(mode) != SQLITE_ROW ||
        sqlite3_column_type(mode, 0) != SQLITE_TEXT ||
        strcmp((const char*)sqlite3_column_text(mode, 0), "delete")) {
        sqlite3_finalize(mode);
        snprintf(error, error_size, "cannot put the cloned index in delete-journal mode");
        goto done;
    }
    sqlite3_finalize(mode);
    if (sqlite_table(db, vector ? "chunks" : "messages", error, error_size))
        goto done;
    if (vector && sqlite_table(db, "progress", error, error_size)) goto done;
    const char* query = vector
        ? "SELECT version, conversation_id, digest, model FROM metadata"
        : "SELECT version, conversation_id, digest FROM metadata";
    if (sqlite3_prepare_v2(db, query, -1, &statement, NULL) != SQLITE_OK) {
        snprintf(error, error_size, "%s", sqlite3_errmsg(db));
        goto done;
    }
    int rc = sqlite3_step(statement);
    if (rc != SQLITE_ROW ||
        sqlite3_column_type(statement, 0) != SQLITE_INTEGER ||
        sqlite3_column_int(statement, 0) != 1 ||
        !sqlite_text(statement, 1, source_id) ||
        !sqlite_text(statement, 2, digest) ||
        (vector && (!sqlite3_column_text(statement, 3) ||
                    sqlite3_column_type(statement, 3) != SQLITE_TEXT ||
                    !*sqlite3_column_text(statement, 3))) ||
        sqlite3_step(statement) != SQLITE_DONE) {
        sqlite3_finalize(statement);
        statement = NULL;
        snprintf(error, error_size, "index is stale or incompatible");
        goto done;
    }
    sqlite3_finalize(statement);
    statement = NULL;
    if (vector) {
        if (sqlite3_prepare_v2(
                db, "SELECT message_count FROM progress", -1, &statement, NULL) != SQLITE_OK) {
            snprintf(error, error_size, "%s", sqlite3_errmsg(db));
            goto done;
        }
        if (sqlite3_step(statement) != SQLITE_ROW ||
            sqlite3_column_type(statement, 0) != SQLITE_INTEGER ||
            sqlite3_column_int64(statement, 0) != (sqlite3_int64)message_count ||
            sqlite3_step(statement) != SQLITE_DONE) {
            sqlite3_finalize(statement);
            statement = NULL;
            snprintf(error, error_size, "index has invalid progress");
            goto done;
        }
        sqlite3_finalize(statement);
        statement = NULL;
    }
    if (sqlite3_exec(db, "BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK) {
        snprintf(error, error_size, "%s", sqlite3_errmsg(db));
        goto done;
    }
    transaction = 1;
    if (sqlite3_prepare_v2(
            db, "UPDATE metadata SET conversation_id = ? WHERE conversation_id = ?",
            -1, &statement, NULL) != SQLITE_OK) {
        snprintf(error, error_size, "%s", sqlite3_errmsg(db));
        goto done;
    }
    sqlite3_bind_text(statement, 1, target_id, -1, SQLITE_STATIC);
    sqlite3_bind_text(statement, 2, source_id, -1, SQLITE_STATIC);
    if (sqlite3_step(statement) != SQLITE_DONE || sqlite3_changes(db) != 1) {
        snprintf(error, error_size, "index metadata was not unique");
        goto done;
    }
    sqlite3_finalize(statement);
    statement = NULL;
    if (sqlite3_exec(db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) {
        snprintf(error, error_size, "%s", sqlite3_errmsg(db));
        goto done;
    }
    transaction = 0;
    result = 0;
done:
    sqlite3_finalize(statement);
    if (transaction) sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL);
    if (db && sqlite3_close(db) && !result) {
        snprintf(error, error_size, "could not close the cloned SQLite index");
        result = -1;
    }
    if (!result) {
        char sidecar_error[384] = "";
        int sidecar = sqlite_sidecar(path, sidecar_error, sizeof sidecar_error);
        if (sidecar) {
            snprintf(error, error_size, "%s",
                     sidecar_error[0] ? sidecar_error : "the cloned index retained an SQLite sidecar");
            result = -1;
        }
    }
    if (!result && sync_file(path) < 0) result = -1;
    return result;
}

static void append_index_fallback(
    ConversationFork* result, const char* name, const char* detail) {
    char one[640];
    snprintf(one, sizeof one, "%s%s%s%s",
             result->index_fallback[0] ? "; " : "",
             name, detail && detail[0] ? ": " : "", detail ? detail : "");
    size_t used = strlen(result->index_fallback);
    size_t room = sizeof result->index_fallback - 1 - used;
    strncat(result->index_fallback + used, one,
            room < strlen(one) ? room : strlen(one));
}

static void copy_history_index(
    const char* source_directory, const char* target_directory,
    const char* source_id, const char* target_id, const char* digest,
    const char* name, int vector, size_t message_count, ConversationFork* result) {
    char source[1200], target[1200], error[384] = "";
    if (pathf(source, sizeof source, "%s/%s", source_directory, name) ||
        pathf(target, sizeof target, "%s/%s", target_directory, name)) {
        append_index_fallback(result, name, strerror(errno));
        return;
    }
    struct stat info;
    if (lstat(source, &info)) {
        if (errno != ENOENT) append_index_fallback(result, name, strerror(errno));
        return;
    }
    int sidecar = sqlite_sidecar(source, error, sizeof error);
    if (sidecar) {
        append_index_fallback(result, name, error[0] ? error : "cannot inspect SQLite sidecars");
        return;
    }
    int target_fd = open(target_directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (target_fd < 0) {
        append_index_fallback(result, name, strerror(errno));
        return;
    }
    int unavailable = 0;
    int cloned = clone_file(source, target_fd, name, &unavailable);
    if (close(target_fd) && !cloned) cloned = -1;
    if (cloned) {
        append_index_fallback(result, name,
                              unavailable ? "clonefile() is unavailable" : strerror(errno));
        remove_sqlite_file(target);
        return;
    }
    if (rekey_history_index(
            target, vector, source_id, target_id, digest, message_count,
            error, sizeof error)) {
        remove_sqlite_file(target);
        append_index_fallback(result, name, error);
        return;
    }
    if (vector) result->vector_index_cloned = 1;
    else result->history_index_cloned = 1;
}

static void copy_history_indexes(
    const char* source_directory, const char* target_directory,
    const char* source_id, const char* target_id, const JVal* messages,
    ConversationFork* result) {
    char digest[65];
    if (messages_digest(messages, digest)) {
        append_index_fallback(result, "history indexes", "cannot digest canonical messages");
        return;
    }
    copy_history_index(
        source_directory, target_directory, source_id, target_id, digest,
        "history.sqlite3", 0, messages->count, result);
    copy_history_index(
        source_directory, target_directory, source_id, target_id, digest,
        "history-vectors.sqlite3", 1, messages->count, result);
}

static int rewrite_metadata(const char* path, const char* new_id) {
    int fd = open(path, O_RDWR | O_NOFOLLOW);
    if (fd < 0) return -1;
    unsigned char metadata[META_SIZE];
    int result = pread(fd, metadata, sizeof metadata, 0) == sizeof metadata ? 0 : -1;
    if (!result) {
        put_u64(metadata, 16, parse_id(new_id));
        memset(metadata + 52, 0, 4);
        memset(metadata + 56, 0, 8);
        memset(metadata + 64, 0, 4);
        memset(metadata + 68, 0, 128);
        result = pwrite(fd, metadata, sizeof metadata, 0) == sizeof metadata
                     ? fsync(fd) : -1;
    }
    if (close(fd) && !result) result = -1;
    return result;
}

static int clone_images(const char* source, const char* target,
                        int* unavailable) {
    char source_images[1200], target_images[1200];
    if (pathf(source_images, sizeof source_images, "%s/images", source)) return -1;
    struct stat directory;
    if (lstat(source_images, &directory)) return errno == ENOENT ? 0 : -1;
    if (!S_ISDIR(directory.st_mode) || S_ISLNK(directory.st_mode) ||
        directory.st_uid != geteuid() || (directory.st_mode & 077)) {
        errno = EACCES;
        return -1;
    }
    if (pathf(target_images, sizeof target_images, "%s/images", target) ||
        mkdir(target_images, 0700)) return -1;
    int output = open(target_images, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    DIR* input = opendir(source_images);
    if (!input || output < 0) {
        if (output >= 0) close(output);
        if (input) closedir(input);
        return -1;
    }
    int result = 0;
    for (struct dirent* entry; !result && (entry = readdir(input));) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        size_t length = strlen(entry->d_name);
        if (length < sizeof ".patches" - 1 ||
            strcmp(entry->d_name + length - (sizeof ".patches" - 1), ".patches")) continue;
        char source_file[1300];
        if (pathf(source_file, sizeof source_file, "%s/%s",
                 source_images, entry->d_name)) {
            result = -1;
            break;
        }
        int cloned = clone_file(source_file, output, entry->d_name, unavailable);
        if (cloned) {
            result = cloned > 0 ? 1 : -1;
            break;
        }
    }
    if (!result && fsync(output)) result = -1;
    if (closedir(input) && !result) result = -1;
    if (close(output) && !result) result = -1;
    if (!result && sync_directory(target)) result = -1;
    return result;
}

static int clone_state(const char* source, const char* target, int kind,
                       int* unavailable) {
    static const char* qwen_files[] = {"history.tokens", "context.meta",
                                       "mamba.state", "attention.kv"};
    static const char* granite_files[] = {"history.tokens", "context.meta",
                                          "attention.kv"};
    static const char* rwkv_files[] = {"history.tokens", "context.meta",
                                       "rwkv.state"};
    const char* const* files = kind == STATE_RWKV ? rwkv_files :
                               kind == STATE_GRANITE ? granite_files : qwen_files;
    size_t count = kind == STATE_QWEN || kind == STATE_MUSE ? 4 :
                   kind == STATE_GRANITE ? 3 : 3;
    int directory = open(target, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (directory < 0) return -1;
    int result = 0;
    for (size_t i = 0; !result && i < count; i++) {
        char path[1200];
        if (pathf(path, sizeof path, "%s/%s", source, files[i])) {
            result = -1;
            break;
        }
        result = clone_file(path, directory, files[i], unavailable);
    }
    if (!result && fsync(directory)) result = -1;
    if (close(directory) && !result) result = -1;
    return result;
}

static int new_conversation_id(
    const char* ownership_root, const char* engine_root, int state,
    char id[17], char directory[1100], char engine_directory[1100],
    char owner_stage[1100], char engine_stage[1100]) {
    if (pathf(owner_stage, 1100, "%s/.fork-XXXXXX",
              ownership_root) || !mkdtemp(owner_stage)) return -1;
    if (chmod(owner_stage, 0700)) {
        remove_directory(owner_stage);
        return -1;
    }
    if (state) {
        if (pathf(engine_stage, 1100, "%s/.fork-XXXXXX",
                  engine_root) || !mkdtemp(engine_stage)) {
            remove_directory(owner_stage);
            return -1;
        }
        if (chmod(engine_stage, 0700)) {
            remove_directory(engine_stage);
            remove_directory(owner_stage);
            return -1;
        }
    } else {
        engine_stage[0] = '\0';
    }
    for (unsigned attempt = 0; attempt < 128; attempt++) {
        uint64_t random = 0;
        arc4random_buf(&random, sizeof random);
        if (!random) continue;
        snprintf(id, SESSION_ID_LEN + 1, "%016llX", (unsigned long long)random);
        char final_owner[1100], final_engine[1100];
        struct stat info;
        if (pathf(final_owner, sizeof final_owner, "%s/%s",
                  ownership_root, id) ||
            pathf(directory, 1100, "%s/%s", owner_stage, id)) goto fail;
        if (!lstat(final_owner, &info)) continue;
        if (errno != ENOENT) goto fail;
        if (state) {
            if (pathf(final_engine, sizeof final_engine, "%s/%s",
                      engine_root, id) ||
                pathf(engine_directory, 1100, "%s/%s",
                      engine_stage, id)) goto fail;
            if (!lstat(final_engine, &info)) continue;
            if (errno != ENOENT) goto fail;
        }
        if (mkdir(directory, 0700)) goto fail;
        if (sync_directory(owner_stage)) goto fail;
        return 0;
    }
    errno = EEXIST;
fail:
    remove_directory(owner_stage);
    if (engine_stage[0]) remove_directory(engine_stage);
    return -1;
}

static int has_controls(const JVal* messages) {
    for (size_t i = 0; i < messages->count; i++) {
        const JVal* controls = json_get(messages->items[i], "controls");
        const JVal* events = json_get(messages->items[i], "tool_events");
        if (controls && controls->type == J_ARR && controls->count) return 1;
        if (events && events->type == J_ARR && events->count) return 1;
        const JVal* segments = json_get(messages->items[i], "segments");
        if (!segments || segments->type != J_ARR) continue;
        for (size_t j = 0; j < segments->count; j++) {
            const JVal* type = json_get(segments->items[j], "type");
            if (type && type->type == J_STR && !strcmp(type->str, "control"))
                return 1;
        }
    }
    return 0;
}

static int owner_record(const char* directory, const char* engine_id,
                        const char* source_id, const JVal* identity,
                        JVal** out) {
    char path[1200];
    if (pathf(path, sizeof path, "%s/session.json", directory)) return -1;
    JVal* owner = read_json(path, 1u << 20);
    if (!owner) return -1;
    const JVal* version = json_get(owner, "version");
    const JVal* session = json_get(owner, "session_id");
    const JVal* conversation = json_get(owner, "conversation_id");
    const JVal* status = json_get(owner, "status");
    const JVal* turns = json_get(owner, "turns");
    int valid = version && version->type == J_NUM && version->num == 1 &&
                session && session->type == J_STR && session->len == SESSION_ID_LEN &&
                !strcmp(session->str, engine_id) &&
                conversation && conversation->type == J_STR &&
                !strcmp(conversation->str, source_id) &&
                status && status->type == J_STR &&
                (!strcmp(status->str, "clean") || !strcmp(status->str, "active")) &&
                turns && turns->type == J_NUM &&
                turns->num == (int)turns->num && turns->num >= 0 &&
                same_identity(identity, owner);
    if (!valid) {
        json_free(owner);
        errno = EINVAL;
        return -1;
    }
    *out = owner;
    return 0;
}

static void put_target_link(Buf* out, const JVal* source, const char* id) {
    buf_puts(out, "{\"id\":");
    json_put_str(out, id);
    buf_puts(out, ",\"identity\":");
    json_put_value(out, json_get(source, "identity"));
    buf_puts(out, ",\"revision\":");
    json_put_value(out, json_get(source, "revision"));
    buf_puts(out, ",\"digest\":");
    json_put_value(out, json_get(source, "digest"));
    buf_puts(out, ",\"tools_key\":");
    const JVal* tools = json_get(source, "tools_key");
    if (tools) json_put_value(out, tools);
    else buf_puts(out, "null");
    buf_putc(out, '}');
}

static void put_conversation(
    Buf* out, const JVal* source, const char* id,
    const JVal* state_link) {
    const JVal* title = json_get(source, "title");
    const JVal* replayable = json_get(source, "replayable");
    buf_puts(out, "{\"version\":1,\"id\":");
    json_put_str(out, id);
    buf_puts(out, ",\"title\":");
    json_put_value(out, title);
    buf_puts(out, ",\"complete\":true,\"pending\":false,"
                  "\"pending_user\":null,\"replayable\":");
    json_put_value(out, replayable);
    buf_puts(out, ",\"status\":\"clean\",\"messages\":");
    json_put_value(out, json_get(source, "messages"));
    buf_puts(out, ",\"links\":[");
    if (state_link) put_target_link(out, state_link, id);
    buf_puts(out, "]}");
}

static void put_owner(Buf* out, const JVal* source_owner, const char* id) {
    buf_puts(out, "{\"version\":1,\"session_id\":");
    json_put_str(out, id);
    buf_puts(out, ",\"conversation_id\":");
    json_put_str(out, id);
    buf_puts(out, ",\"status\":\"clean\",\"turns\":");
    json_put_value(out, json_get(source_owner, "turns"));
    static const char* fields[] = {"model", "config_hash", "engine_root"};
    for (size_t i = 0; i < sizeof fields / sizeof *fields; i++) {
        buf_putc(out, ',');
        json_put_string(out, fields[i], strlen(fields[i]));
        buf_putc(out, ':');
        json_put_value(out, json_get(source_owner, fields[i]));
    }
    buf_putc(out, '}');
}

int conversation_fork_source(
    const char* ownership_root, const char* source_id,
    char* model, size_t model_size,
    char* engine_id, size_t engine_size,
    char* why, size_t why_size) {
    if (!model || !model_size || !engine_id || !engine_size ||
        !valid_id(source_id)) {
        explain(why, why_size, "invalid conversation ID");
        errno = EINVAL;
        return -1;
    }
    model[0] = engine_id[0] = '\0';
    char id[SESSION_ID_LEN + 1], directory[1100];
    upper_id(id, source_id);
    if (private_directory(ownership_root) ||
        pathf(directory, sizeof directory, "%s/%s", ownership_root, id)) {
        explain(why, why_size, "ownership root is unavailable");
        return -1;
    }
    JVal* conversation = history_read_conversation(directory, id);
    if (!conversation) {
        explain(why, why_size, "conversation record is missing or invalid");
        errno = EINVAL;
        return -1;
    }
    const JVal* messages = json_get(conversation, "messages");
    const JVal* links = json_get(conversation, "links");
    if (messages && messages->type == J_ARR &&
        links && links->type == J_ARR) {
        for (size_t i = links->count; i > 0; i--) {
            const JVal* link = links->items[i - 1];
            const JVal* link_id = json_get(link, "id");
            const JVal* revision = json_get(link, "revision");
            const JVal* digest = json_get(link, "digest");
            if (!link_id || link_id->type != J_STR ||
                link_id->len != SESSION_ID_LEN ||
                !revision || revision->type != J_NUM ||
                revision->num != messages->count ||
                !digest || digest->type != J_STR || digest->len != 64)
                continue;
            Buf canonical = {0};
            unsigned char sum[CC_SHA256_DIGEST_LENGTH];
            char actual[65];
            json_put_canonical(&canonical, messages);
            CC_SHA256(canonical.p, (CC_LONG)canonical.n, sum);
            static const char hex[] = "0123456789abcdef";
            for (size_t j = 0; j < sizeof sum; j++) {
                actual[2 * j] = hex[sum[j] >> 4];
                actual[2 * j + 1] = hex[sum[j] & 15];
            }
            actual[64] = '\0';
            buf_free(&canonical);
            if (memcmp(actual, digest->str, 64)) continue;
            const JVal* identity = json_get(link, "identity");
            const JVal* name = json_get(identity, "model");
            if (!name || name->type != J_STR ||
                name->len >= model_size) continue;
            snprintf(engine_id, engine_size, "%.*s",
                     SESSION_ID_LEN, link_id->str);
            memcpy(model, name->str, name->len);
            model[name->len] = '\0';
            break;
        }
    }
    json_free(conversation);
    return 0;
}

static int copy_compaction(const char* ownership_root, const char* source_id,
                           const char* target_directory, const char* target_id,
                           int state) {
    char path[1200];
    if (pathf(path, sizeof path, "%s/%s/compaction.json",
             ownership_root, source_id)) return -1;
    JVal* source = read_json(path, 8u << 20);
    if (!source) return errno == ENOENT ? 0 : -1;
    const JVal* version = json_get(source, "version");
    const JVal* covers = json_get(source, "covers");
    const JVal* digest = json_get(source, "digest");
    const JVal* summary = json_get(source, "summary");
    const JVal* engine = json_get(source, "engine");
    int valid = source->type == J_OBJ &&
                version && version->type == J_NUM && version->num == 1 &&
                covers && covers->type == J_NUM &&
                digest && digest->type == J_STR &&
                summary && summary->type == J_STR &&
                engine && engine->type == J_STR;
    int result = 0;
    if (valid) {
        Buf body = {0};
        buf_puts(&body, "{\"version\":1,\"covers\":");
        json_put_value(&body, covers);
        buf_puts(&body, ",\"digest\":");
        json_put_value(&body, digest);
        buf_puts(&body, ",\"summary\":");
        json_put_value(&body, summary);
        buf_puts(&body, ",\"engine\":");
        if (state) json_put_str(&body, target_id);
        else json_put_value(&body, engine);
        buf_putc(&body, '}');
        result = atomic_json(target_directory, "compaction.json", &body);
        buf_free(&body);
    }
    json_free(source);
    return result;
}

static int plan_state(
    const char* ownership_root, const char* engine_root,
    const char* source_id, const char* source_engine_id,
    const char* template_style, int granite_42,
    const JVal* conversation, State* state,
    JVal** owner, char* fallback, size_t fallback_size) {
    memset(state, 0, sizeof *state);
    state->owner_lock.fd = state->context_lock.fd = state->backend_lock.fd = -1;
    state->kind = state_kind(template_style, granite_42);
    if (state->kind == STATE_NONE) {
        explain(fallback, fallback_size,
                "the linked engine has no supported durable state format");
        return 0;
    }
    if (source_engine_id && source_engine_id[0] &&
        !valid_id(source_engine_id)) {
        explain(fallback, fallback_size,
                "the active engine session ID is unavailable");
        return 0;
    }
    const JVal* messages = json_get(conversation, "messages");
    const JVal* links = json_get(conversation, "links");
    for (size_t i = links->count; i > 0; i--) {
        const JVal* link = links->items[i - 1];
        if (complete_link(link, messages, source_engine_id)) {
            state->link = link;
            state->identity = json_get(link, "identity");
            break;
        }
    }
    if (!state->link || !state->identity) {
        explain(fallback, fallback_size,
                "the linked engine does not exactly represent the completed conversation");
        return 0;
    }
    if (pathf(state->owner_directory, sizeof state->owner_directory,
              "%s/%s", ownership_root, source_engine_id) ||
        pathf(state->engine_directory, sizeof state->engine_directory,
              "%s/%s", engine_root, source_engine_id)) return -1;
    if (private_directory(state->owner_directory) ||
        private_directory(state->engine_directory)) {
        explain(fallback, fallback_size,
                "the linked engine ownership or directory is unavailable");
        return 0;
    }
    char path[1300];
    int held = !pathf(path, sizeof path, "%s/owner.lock", state->owner_directory)
               ? lock_path(path, &state->owner_lock, 1) : -1;
    if (!held &&
        !pathf(path, sizeof path, "%s/context.meta", state->engine_directory))
        held = lock_path(path, &state->context_lock, 0);
    if (!held &&
        !pathf(path, sizeof path, "%s/backend.lock", state->engine_directory))
        held = lock_path(path, &state->backend_lock, 0);
    if (held || !socket_absent(state->engine_directory, "backend.sock") ||
        !socket_absent(state->engine_directory, "output.sock")) {
        unlock_state(state);
        if (held && (errno == EWOULDBLOCK || errno == EAGAIN))
            explain(fallback, fallback_size,
                    "the linked engine is still active or owned by another process");
        else
            explain(fallback, fallback_size,
                    "the linked engine state is unavailable");
        json_free(*owner);
        *owner = NULL;
        return 0;
    }
    if (owner_record(state->owner_directory, source_engine_id,
                     source_id, state->identity, owner) ||
        read_metadata(state->engine_directory, source_engine_id, state) ||
        !state_valid(state->engine_directory, state)) {
        unlock_state(state);
        explain(fallback, fallback_size,
                "the linked engine checkpoint is missing, stale, or invalid");
        json_free(*owner);
        *owner = NULL;
        return 0;
    }
    state->present = 1;
    return 0;
}

static int clone_engine(
    const char* target, const char* target_id, State* state,
    int* unavailable, char* fallback, size_t fallback_size) {
    if (mkdir(target, 0700)) return -1;
    int cloned = clone_state(state->engine_directory, target, state->kind,
                             unavailable);
    if (!cloned && (state->kind == STATE_QWEN || state->kind == STATE_MUSE))
        cloned = clone_images(state->engine_directory, target, unavailable);
    if (!cloned) {
        char metadata[1200], lock[1200];
        if (pathf(metadata, sizeof metadata, "%s/context.meta", target) ||
            rewrite_metadata(metadata, target_id) ||
            pathf(lock, sizeof lock, "%s/backend.lock", target) ||
            private_touch(lock) ||
            sync_directory(target)) cloned = -1;
    }
    if (cloned) {
        int saved = errno;
        remove_directory(target);
        if (cloned > 0) {
            explain(fallback, fallback_size,
                    "clonefile() is unavailable: %s", strerror(saved));
            return 1;
        }
        errno = saved;
        return -1;
    }
    return 0;
}

int conversation_fork(
    const char* ownership_root, const char* engine_root,
    const char* source_id, const char* source_engine_id,
    const char* template_style, int granite_42,
    ConversationFork* result, char* why, size_t why_size) {
    memset(result, 0, sizeof *result);
    if (!valid_id(source_id)) {
        explain(why, why_size, "invalid conversation ID");
        errno = EINVAL;
        return -1;
    }
    upper_id(result->source_id, source_id);
    if (private_directory(ownership_root) || private_directory(engine_root)) {
        explain(why, why_size, "ownership or engine root is unavailable");
        return -1;
    }
    char directory[1100], path[1200];
    if (pathf(directory, sizeof directory, "%s/%s",
             ownership_root, result->source_id)) return -1;
    Lock conversation_lock = {-1};
    if (private_directory(directory) ||
        pathf(path, sizeof path, "%s/conversation.lock", directory) ||
        lock_path(path, &conversation_lock, 0)) {
        explain(why, why_size, "conversation is still active or owned by another process");
        return -1;
    }
    JVal* conversation = history_read_conversation(directory, result->source_id);
    if (!conversation) {
        unlock(&conversation_lock);
        explain(why, why_size, "conversation record is missing or invalid");
        return -1;
    }
    const JVal* complete = json_get(conversation, "complete");
    const JVal* pending = json_get(conversation, "pending");
    const JVal* replayable = json_get(conversation, "replayable");
    const JVal* status = json_get(conversation, "status");
    const JVal* messages = json_get(conversation, "messages");
    if (!complete || !complete->boolean || !pending || pending->boolean ||
        !replayable || !replayable->boolean ||
        !status || status->type != J_STR || strcmp(status->str, "clean") ||
        !messages || messages->type != J_ARR) {
        unlock(&conversation_lock);
        json_free(conversation);
        explain(why, why_size, "conversation is not a clean, complete, replayable transcript");
        errno = EINVAL;
        return -1;
    }
    result->message_count = messages->count;
    State state;
    JVal* owner = NULL;
    if (plan_state(ownership_root, engine_root, result->source_id,
                   source_engine_id, template_style, granite_42,
                   conversation, &state, &owner,
                   result->fallback, sizeof result->fallback)) {
        unlock_state(&state);
        unlock(&conversation_lock);
        json_free(conversation);
        return -1;
    }
    if (!state.present && has_controls(messages)) {
        unlock_state(&state);
        unlock(&conversation_lock);
        json_free(owner);
        json_free(conversation);
        explain(why, why_size,
                "conversation contains model-specific control tokens and no durable state fork is available");
        errno = EINVAL;
        return -1;
    }

    char target_directory[1100], target_engine[1100];
    char owner_stage[1100], engine_stage[1100];
    char final_owner[1100], final_engine[1100];
    int engine_published = 0;
    if (new_conversation_id(
            ownership_root, engine_root, state.present,
            result->conversation_id, target_directory, target_engine,
            owner_stage, engine_stage)) {
        unlock_state(&state);
        unlock(&conversation_lock);
        json_free(owner);
        json_free(conversation);
        explain(why, why_size, "cannot reserve a new conversation ID: %s",
                strerror(errno));
        return -1;
    }
    int unavailable = 0;
    if (state.present) {
        int cloned = clone_engine(target_engine, result->conversation_id,
                                  &state, &unavailable, result->fallback,
                                  sizeof result->fallback);
        if (cloned < 0) {
            discard_staging(owner_stage, engine_stage);
            unlock_state(&state);
            unlock(&conversation_lock);
            json_free(owner);
            json_free(conversation);
            explain(why, why_size, "cannot clone engine state: %s",
                    strerror(errno));
            return -1;
        }
        if (cloned) {
            state.present = 0;
            json_free(owner);
            owner = NULL;
            if (has_controls(messages)) {
                discard_staging(owner_stage, engine_stage);
                unlock_state(&state);
                unlock(&conversation_lock);
                json_free(conversation);
                explain(why, why_size,
                        "conversation controls require a durable state fork");
                errno = EINVAL;
                return -1;
            }
        }
    }
    if (state.present) {
        char engine_id_file[1200];
        snprintf(result->engine_id, sizeof result->engine_id, "%s",
                 result->conversation_id);
        snprintf(result->mode, sizeof result->mode, "state");
        snprintf(result->state_kind, sizeof result->state_kind, "%s",
                 state_name(state.kind));
        if (pathf(engine_id_file, sizeof engine_id_file,
                  "%s/owner.lock", target_directory) ||
            private_touch(engine_id_file)) goto publish_error;
        Buf body = {0};
        put_owner(&body, owner, result->conversation_id);
        if (atomic_json(target_directory, "session.json", &body)) {
            buf_free(&body);
            goto publish_error;
        }
        buf_free(&body);
    } else {
        snprintf(result->mode, sizeof result->mode, "replay");
        result->engine_id[0] = '\0';
    }
    char lock[1200];
    if (pathf(lock, sizeof lock, "%s/conversation.lock", target_directory) ||
        private_touch(lock)) goto publish_error;
    Buf body = {0};
    put_conversation(&body, conversation, result->conversation_id,
                     state.present ? state.link : NULL);
    if (atomic_json(target_directory, "conversation.json", &body)) {
        buf_free(&body);
        goto publish_error;
    }
    buf_free(&body);
    if (copy_compaction(ownership_root, result->source_id, target_directory,
                        result->conversation_id, state.present)) goto publish_error;
    copy_history_indexes(
        directory, target_directory, result->source_id, result->conversation_id,
        messages, result);
    if (sync_directory(target_directory)) goto publish_error;
    if (state.present) {
        if (sync_directory(engine_stage)) goto publish_error;
        if (pathf(final_engine, sizeof final_engine, "%s/%s",
                  engine_root, result->conversation_id) ||
            rename(target_engine, final_engine)) goto publish_error;
        engine_published = 1;
        if (sync_directory(engine_root)) goto publish_error;
    }
    if (pathf(final_owner, sizeof final_owner, "%s/%s",
              ownership_root, result->conversation_id) ||
        rename(target_directory, final_owner)) goto publish_error;
    if (sync_directory(ownership_root))
        fprintf(stderr, "moirai: fork %s was published, but its directory sync failed: %s\n",
                result->conversation_id, strerror(errno));
    discard_staging(owner_stage, engine_stage);
    unlock_state(&state);
    unlock(&conversation_lock);
    json_free(owner);
    json_free(conversation);
    return 0;

publish_error: {
        int saved = errno;
        if (engine_published) remove_directory(final_engine);
        discard_staging(owner_stage, engine_stage);
        unlock_state(&state);
        unlock(&conversation_lock);
        json_free(owner);
        json_free(conversation);
        errno = saved ? saved : EIO;
        explain(why, why_size, "cannot publish the fork: %s", strerror(errno));
        return -1;
    }
}

void conversation_fork_json(const ConversationFork* result, Buf* out) {
    buf_puts(out, "{\"source_id\":");
    json_put_str(out, result->source_id);
    buf_puts(out, ",\"conversation_id\":");
    json_put_str(out, result->conversation_id);
    buf_puts(out, ",\"mode\":");
    json_put_str(out, result->mode);
    buf_puts(out, ",\"engine_id\":");
    if (result->engine_id[0]) json_put_str(out, result->engine_id);
    else buf_puts(out, "null");
    if (result->state_kind[0]) {
        buf_puts(out, ",\"state_kind\":");
        json_put_str(out, result->state_kind);
    } else if (result->fallback[0]) {
        buf_puts(out, ",\"state_fallback\":");
        json_put_str(out, result->fallback);
    }
    buf_puts(out, ",\"history_indexes\":[");
    int first = 1;
    if (result->history_index_cloned) {
        json_put_str(out, "history.sqlite3");
        first = 0;
    }
    if (result->vector_index_cloned) {
        if (!first) buf_putc(out, ',');
        json_put_str(out, "history-vectors.sqlite3");
    }
    buf_putc(out, ']');
    if (result->index_fallback[0]) {
        buf_puts(out, ",\"history_index_fallback\":");
        json_put_str(out, result->index_fallback);
    }
    buf_puts(out, ",\"pending_preserved_in_source\":");
    buf_puts(out, result->pending_preserved ? "true" : "false");
    buf_printf(out, ",\"message_count\":%zu}", result->message_count);
}
