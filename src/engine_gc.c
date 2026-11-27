#include "engine_gc.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "buf.h"
#include "json.h"

#define QUARANTINE_PREFIX ".moirai-gc-"

int engine_keep_requested(void) {
    return getenv("MOIRAI_KEEP_ENGINE_SESSIONS") != NULL;
}

int id_is_session_id(const char* s, size_t n) {
    if (n != SESSION_ID_LEN) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isxdigit((unsigned char)s[i])) return 0;
    return 1;
}

static void id_upper(char* out, const char* id) {
    for (size_t i = 0; i < SESSION_ID_LEN; i++)
        out[i] = (char)toupper((unsigned char)id[i]);
    out[SESSION_ID_LEN] = 0;
}

void idset_free(IdSet* set) {
    free(set->ids);
    set->ids = NULL;
    set->n = set->cap = 0;
}

int idset_has(const IdSet* set, const char* id) {
    char upper[SESSION_ID_LEN + 1];
    id_upper(upper, id);
    for (size_t i = 0; i < set->n; i++)
        if (!memcmp(set->ids[i], upper, SESSION_ID_LEN)) return 1;
    return 0;
}

static void idset_add(IdSet* set, const char* id) {
    if (idset_has(set, id)) return;
    if (set->n == set->cap) {
        set->cap = set->cap ? set->cap * 2 : 16;
        set->ids = realloc(set->ids, set->cap * sizeof *set->ids);
    }
    id_upper(set->ids[set->n++], id);
}

static int read_file(const char* path, Buf* out) {
    FILE* file = fopen(path, "r");
    if (!file) return -1;
    char chunk[4096];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, file)) > 0) buf_put(out, chunk, n);
    int bad = ferror(file);
    fclose(file);
    return bad ? -1 : 0;
}

int conversation_links(const char* path, IdSet* set) {
    Buf text = {0};
    if (read_file(path, &text) != 0) {
        buf_free(&text);
        return errno == ENOENT ? 0 : -1;
    }
    JVal* root = json_parse(text.p, text.n);
    buf_free(&text);
    if (!root) return -1;
    const JVal* links = json_get(root, "links");
    if (!links || links->type != J_ARR) {
        json_free(root);
        return -1;
    }
    for (size_t i = 0; i < links->count; i++) {
        const JVal* id = json_get(links->items[i], "id");
        if (id && id->type == J_STR && id_is_session_id(id->str, id->len))
            idset_add(set, id->str);
    }
    json_free(root);
    return 0;
}

/* A socket that accepts a connection has a live process behind it. */
static int socket_in_use(const char* path) {
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (!S_ISSOCK(st.st_mode)) return 0;
    struct sockaddr_un addr;
    size_t n = strlen(path);
    if (n >= sizeof addr.sun_path) return 1; /* cannot be probed: keep the session */
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, n + 1);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return 1;
    int connected = connect(fd, (struct sockaddr*)&addr, sizeof addr) == 0;
    int refused = errno == ECONNREFUSED || errno == ENOENT;
    close(fd);
    return connected || !refused;
}

/* Session directories hold plain files and sockets only; anything else is left for a person. */
static int remove_files(const char* dir) {
    DIR* d = opendir(dir);
    if (!d) return -1;
    int dfd = dirfd(d);
    int rc = 0;
    struct dirent* e;
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (unlinkat(dfd, e->d_name, 0) != 0) rc = -1;
    }
    closedir(d);
    return rc == 0 && rmdir(dir) == 0 ? 0 : -1;
}

EngineRemoval engine_session_remove(const char* root, const char* id) {
    char dir[1024], lock_path[1100], sock[1100], quarantine[1024];
    struct stat st;
    if (!id_is_session_id(id, strlen(id))) return ENGINE_FAILED;
    snprintf(dir, sizeof dir, "%s/%.*s", root, SESSION_ID_LEN, id);
    if (lstat(dir, &st) != 0) return errno == ENOENT ? ENGINE_MISSING : ENGINE_FAILED;
    if (!S_ISDIR(st.st_mode)) return ENGINE_FAILED;

    snprintf(lock_path, sizeof lock_path, "%s/backend.lock", dir);
    int lock = open(lock_path, O_RDWR | O_NOFOLLOW);
    if (lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) != 0) {
        close(lock);
        return ENGINE_BUSY;
    }
    EngineRemoval result = ENGINE_BUSY;
    static const char* const sockets[] = {"backend.sock", "output.sock"};
    for (size_t i = 0; i < sizeof sockets / sizeof *sockets; i++) {
        snprintf(sock, sizeof sock, "%s/%s", dir, sockets[i]);
        if (socket_in_use(sock)) goto done;
    }
    snprintf(quarantine, sizeof quarantine, "%s/" QUARANTINE_PREFIX "%.*s",
             root, SESSION_ID_LEN, id);
    result = ENGINE_FAILED;
    if (rename(dir, quarantine) != 0) goto done;
    if (remove_files(quarantine) == 0) result = ENGINE_REMOVED;
done:
    if (lock >= 0) close(lock);
    return result;
}

typedef struct {
    char id[SESSION_ID_LEN + 1];
} Entry;

static int list_ids(const char* root, int quarantined, Entry** out, size_t* count) {
    DIR* d = opendir(root);
    if (!d) return -1;
    size_t cap = 0, n = 0;
    Entry* items = NULL;
    size_t prefix = quarantined ? sizeof QUARANTINE_PREFIX - 1 : 0;
    struct dirent* e;
    while ((e = readdir(d)) != NULL) {
        if (quarantined && strncmp(e->d_name, QUARANTINE_PREFIX, prefix)) continue;
        const char* name = e->d_name + (quarantined ? prefix : 0);
        if (!id_is_session_id(name, strlen(name))) continue;
        if (n == cap) {
            cap = cap ? cap * 2 : 64;
            items = realloc(items, cap * sizeof *items);
        }
        id_upper(items[n++].id, name);
    }
    closedir(d);
    *out = items;
    *count = n;
    return 0;
}

/* Every link in every conversation of every ownership root; a record that cannot be read stops the sweep. */
static int collect_references(const EngineSweep* sweep, IdSet* references, char* why, size_t why_n) {
    for (size_t r = 0; r < sweep->nroots; r++) {
        Entry* conversations = NULL;
        size_t count = 0;
        if (list_ids(sweep->ownership_roots[r], 0, &conversations, &count) != 0) {
            snprintf(why, why_n, "cannot read ownership root %s", sweep->ownership_roots[r]);
            return -1;
        }
        for (size_t i = 0; i < count; i++) {
            char path[1100], lock[1100];
            struct stat st;
            snprintf(path, sizeof path, "%s/%s/conversation.json",
                     sweep->ownership_roots[r], conversations[i].id);
            snprintf(lock, sizeof lock, "%s/%s/conversation.lock",
                     sweep->ownership_roots[r], conversations[i].id);
            if (stat(path, &st) != 0 && stat(lock, &st) == 0) {
                snprintf(why, why_n, "conversation record is missing: %s", path);
                free(conversations);
                return -1;
            }
            if (conversation_links(path, references) != 0) {
                snprintf(why, why_n, "conversation record is unreadable: %s", path);
                free(conversations);
                return -1;
            }
        }
        free(conversations);
    }
    return 0;
}

static time_t newest_change(const char* root, const char* id) {
    static const char* const files[] = {"", "/context.meta", "/history.tokens"};
    time_t newest = 0;
    for (size_t i = 0; i < sizeof files / sizeof *files; i++) {
        char path[1100];
        struct stat st;
        snprintf(path, sizeof path, "%s/%.*s%s", root, SESSION_ID_LEN, id, files[i]);
        if (stat(path, &st) == 0 && st.st_mtime > newest) newest = st.st_mtime;
    }
    return newest;
}

static void put_ids(Buf* out, const char* key, const IdSet* ids) {
    buf_putc(out, '"');
    buf_puts(out, key);
    buf_puts(out, "\":[");
    for (size_t i = 0; i < ids->n; i++) {
        if (i) buf_putc(out, ',');
        buf_printf(out, "\"%.*s\"", SESSION_ID_LEN, ids->ids[i]);
    }
    buf_putc(out, ']');
}

int engine_sweep(const EngineSweep* sweep) {
    IdSet references = {0}, collectable = {0}, removed = {0}, busy = {0}, failed = {0};
    char why[1200];
    int status = 0;
    if (collect_references(sweep, &references, why, sizeof why) != 0) {
        fprintf(stderr, "moirai: %s; nothing was removed\n", why);
        return 1;
    }
    Entry* sessions = NULL;
    size_t count = 0;
    if (list_ids(sweep->engine_root, 0, &sessions, &count) != 0) {
        fprintf(stderr, "moirai: cannot read %s\n", sweep->engine_root);
        idset_free(&references);
        return 1;
    }
    time_t cutoff = time(NULL) - (time_t)sweep->min_age_days * 86400;
    size_t too_new = 0, referenced = 0;
    for (size_t i = 0; i < count; i++) {
        const char* id = sessions[i].id;
        if (idset_has(&references, id)) {
            referenced++;
        } else if (newest_change(sweep->engine_root, id) > cutoff) {
            too_new++;
        } else if (!sweep->remove) {
            idset_add(&collectable, id);
        } else {
            switch (engine_session_remove(sweep->engine_root, id)) {
            case ENGINE_REMOVED: idset_add(&removed, id); break;
            case ENGINE_BUSY: idset_add(&busy, id); break;
            case ENGINE_MISSING: break;
            default: idset_add(&failed, id); status = 1;
            }
        }
    }
    free(sessions);

    /* Directories left by an interrupted removal are unreferenced by construction. */
    Entry* leftovers = NULL;
    size_t nleft = 0;
    size_t finished = 0;
    if (list_ids(sweep->engine_root, 1, &leftovers, &nleft) == 0) {
        for (size_t i = 0; i < nleft; i++) {
            char path[1100];
            snprintf(path, sizeof path, "%s/" QUARANTINE_PREFIX "%.*s",
                     sweep->engine_root, SESSION_ID_LEN, leftovers[i].id);
            if (!sweep->remove) idset_add(&collectable, leftovers[i].id);
            else if (remove_files(path) == 0) finished++;
            else { idset_add(&failed, leftovers[i].id); status = 1; }
        }
        free(leftovers);
    }

    Buf out = {0};
    buf_puts(&out, "{\"engine_root\":");
    json_put_string(&out, sweep->engine_root, strlen(sweep->engine_root));
    buf_printf(&out, ",\"min_age_days\":%d,\"mode\":\"%s\",\"referenced\":%zu,\"too_new\":%zu,",
               sweep->min_age_days, sweep->remove ? "remove" : "report", referenced, too_new);
    put_ids(&out, "collectable", &collectable);
    buf_putc(&out, ',');
    put_ids(&out, "removed", &removed);
    buf_putc(&out, ',');
    put_ids(&out, "busy", &busy);
    buf_putc(&out, ',');
    put_ids(&out, "failed", &failed);
    buf_printf(&out, ",\"finished_interrupted\":%zu}\n", finished);
    fwrite(out.p, 1, out.n, stdout);
    buf_free(&out);
    idset_free(&references);
    idset_free(&collectable);
    idset_free(&removed);
    idset_free(&busy);
    idset_free(&failed);
    return status;
}
