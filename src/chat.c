#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <regex.h>
#include <libgen.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>

#include "buf.h"
#include "chatframe.h"
#include "json.h"
#include "web.h"

extern char **environ;

#define MAX_FRAME_BYTES (32u << 20)
#define SESSION_ID_LEN 16
#define MAX_READ_BYTES (48u << 10)
#define MAX_SEARCH_FILE_BYTES (2u << 20)
#define MAX_MATCHES 100
#define MAX_LINE_CHARS 400
#define MAX_OUTPUT_BYTES (32u << 10)
#define MAX_EDIT_BYTES (2u << 20)
#define DEFAULT_TIMEOUT 60
#define MAX_TIMEOUT 1800
#define DEFAULT_TOOL_ROUNDS 256

typedef struct {
    char socket_path[sizeof(((struct sockaddr_un*)0)->sun_path)];
    char* model;
    char session[SESSION_ID_LEN + 1];
    int keep;
    int hide_reasoning;
    int no_thinking;
    int no_events;
    int color;
    int tool_rounds;
    int client_tools_known;
    int client_tools_supported;
    char* effort;
    char workspace[PATH_MAX];
    char state_root[PATH_MAX];
    char start_directory[PATH_MAX];
    int session_active;
    int read_only;
    int read_only_override;
    int workspace_override;
    int workspace_disabled;
    int approve_all;
    int approvals; /* 0 terminal, 1 gateway, 2 both */
    int suspend; /* 0 auto, 1 ask, 2 never */
    int interactive;
    int approved_edits;
    int approved_commands;
    char deferred_input[4096];
    WebServer web; /* read-only web UI on 127.0.0.1; see /web */
    int turn_active; /* nonzero while a turn state machine is in flight */
} Chat;

typedef struct {
    char id[128];
    char name[64];
    Buf arguments;
} ToolCall;

static const char HELP[] =
    "Commands:\n"
    "  /list [N]         the newest conversations\n"
    "  /new              release this conversation and start another\n"
    "  /resume ID        go on with a conversation; restore its remembered workspace\n"
    "  /fork             make an independent copy and continue in it\n"
    "  /compact          summarize older messages and replace the active model context\n"
    "  /history [N]      the last N messages (default 10)\n"
    "  /model [ID]       show models, or switch the conversation\n"
    "  /title TEXT       set its title (empty text clears it)\n"
    "  /help             this text\n"
    "  /tools            show the workspace and available client tools\n"
    "  /web [PORT]       start the read-only web UI on 127.0.0.1:PORT (default 28888),\n"
    "                    printing its URL and a one-time OTP; /web off stops it\n"
    "  /quit             release the conversation and leave\n"
    "  //TEXT            send a message beginning with /\n";

static void usage(const char* program) {
    fprintf(stderr,
            "usage: %s [--home ABSOLUTE_PATH | --socket PATH] [--model ID] [--resume ID | --last] [--list]\n"
            "          [--keep] [--effort low|medium|xhigh] [--no-think]\n"
            "          [--hide-reasoning] [--no-events]\n"
            "          [--tool-rounds N (default: 256)]\n"
            "          [--workspace DIR | --no-workspace] [--read-only] [--yes]\n"
            "          [--approvals terminal|gateway|both] [--suspend auto|ask|never]\n", program);
}

static int streq(const JVal* value, const char* wanted) {
    return value && value->type == J_STR && !strcmp(value->str, wanted);
}

static void put_printable(Buf* out, const char* text, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)text[i];
        if (ch == '\n' || ch == '\t' || (ch >= 32 && ch < 127)) buf_putc(out, ch);
        else buf_printf(out, "\\x%02x", ch);
    }
}

static void print_safe(const char* text) {
    Buf safe = {0};
    put_printable(&safe, text, strlen(text));
    fputs(safe.p ? safe.p : "", stdout);
    buf_free(&safe);
}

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

static int native_connect(const Chat* chat) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un address = {0};
    address.sun_family = AF_UNIX;
    if (strlen(chat->socket_path) >= sizeof address.sun_path) {
        close(fd);
        errno = ENAMETOOLONG;
        return -1;
    }
    strcpy(address.sun_path, chat->socket_path);
    if (connect(fd, (struct sockaddr*)&address, sizeof address)) {
        int error = errno;
        close(fd);
        errno = error;
        return -1;
    }
    return fd;
}

static int native_send(int fd, const char* request, size_t n) {
    ChatFrame frame;
    chatframe_init(&frame, fd, MAX_FRAME_BYTES);
    if (chatframe_request(&frame, (const unsigned char*)request, n) != CF_DONE) return -1;
    return chatframe_write(&frame) == CF_DONE ? 0 : -1;
}

static JVal* native_frame(int fd) {
    ChatFrame frame;
    chatframe_init(&frame, fd, MAX_FRAME_BYTES);
    if (chatframe_read(&frame) != CF_DONE) return NULL;
    size_t length;
    const unsigned char* body = chatframe_body(&frame, &length);
    JVal* value = json_parse((const char*)body, length);
    chatframe_reset(&frame);
    return value;
}

static JVal* native_unary(const Chat* chat, const char* request) {
    int fd = native_connect(chat);
    if (fd < 0) return NULL;
    ChatFrame frame;
    chatframe_init(&frame, fd, MAX_FRAME_BYTES);
    JVal* reply = NULL;
    if (chatframe_request(&frame, (const unsigned char*)request, strlen(request)) == CF_DONE &&
        chatframe_write(&frame) == CF_DONE &&
        chatframe_read(&frame) == CF_DONE) {
        size_t length;
        reply = json_parse((const char*)chatframe_body(&frame, &length), length);
    }
    chatframe_reset(&frame);
    close(fd);
    return reply;
}

static void gateway_error(const JVal* reply) {
    const JVal* error = json_get(reply, "error");
    const JVal* message = json_get(error, "message");
    fprintf(stderr, "moirai-chat: %s\n",
            message && message->type == J_STR ? message->str : "the gateway failed");
}

static JVal* unary(Chat* chat, const char* op, const char* extra) {
    Buf request = {0};
    buf_puts(&request, "{\"v\":1,\"op\":");
    json_put_str(&request, op);
    if (extra && *extra) {
        buf_putc(&request, ',');
        buf_puts(&request, extra);
    }
    buf_putc(&request, '}');
    JVal* reply = native_unary(chat, request.p);
    buf_free(&request);
    if (!reply) {
        fprintf(stderr, "moirai-chat: cannot reach the gateway at %s: %s\n",
                chat->socket_path, strerror(errno));
        return NULL;
    }
    const JVal* ok = json_get(reply, "ok");
    if (!ok || !ok->boolean) {
        gateway_error(reply);
        json_free(reply);
        return NULL;
    }
    return reply;
}

static char* default_socket_path(const char* explicit_home) {
    const char* root = getenv("MOIRAI_PATH");
    const char* home = getenv("HOME");
    Buf path = {0};
    if (explicit_home && *explicit_home)
        buf_printf(&path, "%s/.moirai/run/moirai.sock", explicit_home);
    else if (root && *root) buf_printf(&path, "%s/run/moirai.sock", root);
    else buf_printf(&path, "%s/.moirai/run/moirai.sock", home && *home ? home : ".");
    char* value = str_dup_n(path.p, path.n);
    buf_free(&path);
    return value;
}

static int client_state_root(const char* explicit_home, char out[PATH_MAX]) {
    const char* root = getenv("MOIRAI_PATH");
    if (explicit_home && *explicit_home) {
        if (snprintf(out, PATH_MAX, "%s/.moirai", explicit_home) >= PATH_MAX) return -1;
    } else if (root && *root) {
        if (root[0] != '/') {
            fprintf(stderr, "moirai-chat: MOIRAI_PATH must be absolute, not %s\n", root);
            return -1;
        }
        if (snprintf(out, PATH_MAX, "%s", root) >= PATH_MAX) return -1;
    } else {
        const char* home = getenv("HOME");
        if (!home || !*home || snprintf(out, PATH_MAX, "%s/.moirai", home) >= PATH_MAX) return -1;
    }
    char resolved[PATH_MAX];
    if (realpath(out, resolved) && snprintf(out, PATH_MAX, "%s", resolved) >= PATH_MAX) return -1;
    return 0;
}

static int make_private_tree(const char* path) {
    char partial[PATH_MAX];
    size_t n = strlen(path);
    if (!n || n >= sizeof partial) return -1;
    memcpy(partial, path, n + 1);
    for (size_t i = 1; i <= n; i++) {
        if (partial[i] != '/' && partial[i] != '\0') continue;
        char saved = partial[i];
        partial[i] = '\0';
        if (mkdir(partial, 0700) != 0 && errno != EEXIST) return -1;
        partial[i] = saved;
    }
    struct stat metadata;
    if (lstat(path, &metadata) || !S_ISDIR(metadata.st_mode) ||
        metadata.st_uid != geteuid() || S_ISLNK(metadata.st_mode)) {
        errno = EACCES;
        return -1;
    }
    if (chmod(path, 0700)) return -1;
    return 0;
}

static int check_private_directory(const char* path) {
    struct stat metadata;
    if (lstat(path, &metadata)) return -1;
    if (!S_ISDIR(metadata.st_mode) || S_ISLNK(metadata.st_mode) ||
        metadata.st_uid != geteuid() || (metadata.st_mode & 077)) {
        errno = EACCES;
        return -1;
    }
    return 0;
}

static int workspace_state_path(const Chat* chat, const char* session,
                                char out[PATH_MAX], char directory[PATH_MAX]) {
    if (!chat->state_root[0] || strlen(session) != SESSION_ID_LEN) {
        errno = EINVAL;
        return -1;
    }
    if (snprintf(directory, PATH_MAX, "%s/chat/workspaces", chat->state_root) >= PATH_MAX ||
        snprintf(out, PATH_MAX, "%s/%s.json", directory, session) >= PATH_MAX) {
        errno = ENAMETOOLONG;
        return -1;
    }
    return 0;
}

static int remember_workspace(const Chat* chat) {
    if (!chat->session[0]) return 0;
    char path[PATH_MAX], directory[PATH_MAX], temporary[PATH_MAX + 32];
    if (workspace_state_path(chat, chat->session, path, directory)) return -1;
    char client_directory[PATH_MAX];
    if (snprintf(client_directory, sizeof client_directory, "%s/chat", chat->state_root)
            >= (int)sizeof client_directory) {
        errno = ENAMETOOLONG;
        return -1;
    }
    if (chat->workspace_disabled) {
        if (check_private_directory(chat->state_root) ||
            check_private_directory(client_directory) ||
            check_private_directory(directory)) {
            return errno == ENOENT ? 0 : -1;
        }
        return unlink(path) == 0 || errno == ENOENT ? 0 : -1;
    }
    if (!chat->workspace[0]) return 0;
    if (make_private_tree(chat->state_root) ||
        make_private_tree(client_directory) ||
        make_private_tree(directory)) return -1;
    int written = snprintf(temporary, sizeof temporary, "%s/.%s.%ld.tmp",
                           directory, chat->session, (long)getpid());
    if (written < 0 || (size_t)written >= sizeof temporary) {
        errno = ENAMETOOLONG;
        return -1;
    }
    Buf body = {0};
    buf_puts(&body, "{\"version\":1,\"workspace\":");
    json_put_str(&body, chat->workspace);
    buf_puts(&body, ",\"read_only\":");
    buf_puts(&body, chat->read_only ? "true" : "false");
    buf_putc(&body, '}');
    int fd = open(temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    int error = 0;
    if (fd < 0) error = errno;
    else if (write_all(fd, body.p ? body.p : "", body.n) ||
             fchmod(fd, 0600) || fsync(fd)) error = errno;
    if (fd >= 0 && close(fd)) error = error ? error : errno;
    if (!error && rename(temporary, path)) error = errno;
    if (error) {
        unlink(temporary);
        buf_free(&body);
        errno = error;
        return -1;
    }
    fd = open(directory, O_RDONLY);
    if (fd >= 0) {
        (void)fsync(fd);
        close(fd);
    }
    buf_free(&body);
    return 0;
}

static int clear_workspace(Chat* chat) {
    chat->workspace[0] = '\0';
    chat->read_only = 0;
    if (chdir(chat->start_directory)) {
        fprintf(stderr, "moirai-chat: cannot return to %s: %s\n",
                chat->start_directory, strerror(errno));
        return -1;
    }
    return 0;
}

#define WORKSPACE_STATE_MAX (16u << 10)

static char* read_workspace_state(const char* path) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return NULL;
    struct stat metadata;
    if (fstat(fd, &metadata) || !S_ISREG(metadata.st_mode) ||
        metadata.st_uid != geteuid() || (metadata.st_mode & 077) ||
        metadata.st_size < 1 || metadata.st_size > (off_t)WORKSPACE_STATE_MAX) {
        close(fd);
        errno = EINVAL;
        return NULL;
    }
    size_t size = (size_t)metadata.st_size;
    char* text = malloc(size + 1);
    if (!text) {
        close(fd);
        return NULL;
    }
    size_t at = 0;
    while (at < size) {
        ssize_t got = read(fd, text + at, size - at);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            int error = got ? errno : EINVAL;
            close(fd);
            free(text);
            errno = error;
            return NULL;
        }
        at += (size_t)got;
    }
    close(fd);
    text[size] = '\0';
    return text;
}

static int restore_workspace(Chat* chat) {
    if (chat->workspace_override) {
        if (chat->workspace_disabled) clear_workspace(chat);
        if (remember_workspace(chat)) {
            fprintf(stderr, "moirai-chat: workspace preference was not saved: %s\n",
                    strerror(errno));
        }
        return 0;
    }
    char path[PATH_MAX], directory[PATH_MAX];
    if (workspace_state_path(chat, chat->session, path, directory)) return -1;
    char client_directory[PATH_MAX];
    if (snprintf(client_directory, sizeof client_directory, "%s/chat", chat->state_root)
            >= (int)sizeof client_directory) {
        errno = ENAMETOOLONG;
        return -1;
    }
    if (check_private_directory(chat->state_root) ||
        check_private_directory(client_directory) ||
        check_private_directory(directory)) {
        if (errno == ENOENT) {
            clear_workspace(chat);
            return 0;
        }
        fprintf(stderr, "moirai-chat: saved workspace could not be restored: %s\n", strerror(errno));
        clear_workspace(chat);
        return 0;
    }
    char* text = read_workspace_state(path);
    if (!text && errno == ENOENT) {
        clear_workspace(chat);
        return 0;
    }
    if (!text) {
        fprintf(stderr, "moirai-chat: saved workspace could not be restored: %s\n", strerror(errno));
        clear_workspace(chat);
        return 0;
    }
    JVal* record = json_parse(text, strlen(text));
    const JVal* version = json_get(record, "version");
    const JVal* workspace = json_get(record, "workspace");
    const JVal* read_only = json_get(record, "read_only");
    char resolved[PATH_MAX];
    struct stat metadata;
    const int valid = record && record->type == J_OBJ && version && version->type == J_NUM &&
                      version->num == 1 && workspace && workspace->type == J_STR &&
                      workspace->str[0] == '/' && read_only && read_only->type == J_BOOL &&
                      realpath(workspace->str, resolved) && !stat(resolved, &metadata) &&
                      S_ISDIR(metadata.st_mode);
    if (!valid || chdir(resolved)) {
        fprintf(stderr, "moirai-chat: saved workspace %s could not be restored: %s\n",
                workspace && workspace->type == J_STR ? workspace->str : "?",
                valid ? strerror(errno) : "the state is invalid or the directory is missing");
        clear_workspace(chat);
        json_free(record);
        free(text);
        return 0;
    }
    snprintf(chat->workspace, sizeof chat->workspace, "%s", resolved);
    chat->read_only = read_only->boolean || chat->read_only_override;
    printf("restored workspace %s%s\n", chat->workspace, chat->read_only ? " (read-only)" : "");
    if (chat->read_only_override && remember_workspace(chat)) {
        fprintf(stderr, "moirai-chat: workspace preference was not saved: %s\n", strerror(errno));
    }
    json_free(record);
    free(text);
    return 0;
}

static JVal* list_models(Chat* chat) {
    return unary(chat, "models", NULL);
}

static void set_model_capabilities(Chat* chat, const JVal* model) {
    const JVal* capabilities = model ? json_get(model, "capabilities") : NULL;
    const JVal* client_tools = json_get(capabilities, "client_tools");
    chat->client_tools_known = 1;
    chat->client_tools_supported =
        client_tools && client_tools->type == J_BOOL && client_tools->boolean;
}

static int client_tools_on(const Chat* chat) {
    return chat->workspace[0] && chat->client_tools_known && chat->client_tools_supported;
}

static const char* tool_schema(const char* name) {
    if (!strcmp(name, "read_file"))
        return "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a text file of the workspace. Long files are read in parts; lines are 1-based.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}";
    if (!strcmp(name, "search"))
        return "{\"type\":\"function\",\"function\":{\"name\":\"search\",\"description\":\"Search workspace text files with a regular expression. To list files by name, use an empty pattern and a glob; for Markdown use pattern='' and glob='*.md', not pattern='*.md'. Virtual environments and build directories are skipped.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\",\"description\":\"a regular expression, or empty to list matching files\"},\"glob\":{\"type\":\"string\",\"description\":\"only matching paths, for example *.md\"},\"path\":{\"type\":\"string\",\"description\":\"the directory to search, relative to the workspace\"}},\"required\":[\"pattern\"]}}}";
    if (!strcmp(name, "edit_file"))
        return "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"LIMIT: tool-call bodies in one reply total at most 16 KiB UTF-8. For a large change, emit one edit_file call with a new_text chunk well below the limit, wait for its result, and continue in later tool rounds; never retry an unchanged oversized payload. Replace exact text in a workspace file. To create a large file, use an empty old_text and a small first chunk ending in a unique continuation marker; in later rounds replace only that marker with the next chunk plus the same marker, then replace it with the final chunk.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old_text\":{\"type\":\"string\"},\"new_text\":{\"type\":\"string\",\"description\":\"the next chunk; keep it small enough for the per-reply 16 KiB tool-call limit\"}},\"required\":[\"path\",\"old_text\",\"new_text\"]}}}";
    if (!strcmp(name, "run_command"))
        return "{\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"description\":\"Run a shell command in the workspace and return its exit code and bounded output.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},\"timeout\":{\"type\":\"integer\",\"description\":\"seconds to wait (default 60, at most 1800)\"},\"suspend\":{\"type\":\"boolean\",\"description\":\"Ask to stop the model while this long command runs. Use JSON true or false; otherwise omit it.\"}},\"required\":[\"command\"]}}}";
    if (!strcmp(name, "memory_status"))
        return "{\"type\":\"function\",\"function\":{\"name\":\"memory_status\",\"description\":\"The free memory and pressure level on the gateway machine.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}";
    return NULL;
}

static void native_tool_definitions(Buf* out, const Chat* chat) {
    static const char* names[] = {"read_file", "search", "memory_status", "edit_file", "run_command"};
    buf_puts(out, "[");
    int first = 1;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        if (chat->read_only && i > 2) continue;
        if (!first) buf_putc(out, ',');
        const char* schema = tool_schema(names[i]);
        JVal* parsed = json_parse(schema, strlen(schema));
        const JVal* function = json_get(parsed, "function");
        buf_puts(out, "{\"name\":");
        json_put_value(out, json_get(function, "name"));
        buf_puts(out, ",\"description\":");
        json_put_value(out, json_get(function, "description"));
        buf_puts(out, ",\"parameters\":");
        json_put_value(out, json_get(function, "parameters"));
        buf_putc(out, '}');
        json_free(parsed);
        first = 0;
    }
    buf_putc(out, ']');
}

static int inside_workspace(const Chat* chat, const char* path, char result[PATH_MAX],
                            int must_exist) {
    if (!path || !*path || !chat->workspace[0]) return -1;
    char joined[PATH_MAX];
    if (path[0] == '/') {
        if (snprintf(joined, sizeof joined, "%s", path) >= (int)sizeof joined) return -1;
    } else if (snprintf(joined, sizeof joined, "%s/%s", chat->workspace, path) >= (int)sizeof joined)
        return -1;
    char* resolved = must_exist ? realpath(joined, result) : NULL;
    if (!must_exist) {
        char parent[PATH_MAX];
        char copy[PATH_MAX];
        snprintf(copy, sizeof copy, "%s", joined);
        char* base = strrchr(copy, '/');
        if (!base) return -1;
        *base = 0;
        if (!realpath(copy, parent)) return -1;
        if (snprintf(result, PATH_MAX, "%s/%s", parent, base + 1) >= PATH_MAX) return -1;
        resolved = result;
    }

    if (!resolved) return -1;
    size_t root_n = strlen(chat->workspace);
    if (strncmp(result, chat->workspace, root_n) ||
        (result[root_n] && result[root_n] != '/')) return -1;
    return 0;
}

static int open_workspace_parent(Chat* chat, const char* relative, int create,
                                 int* parent, char leaf[NAME_MAX + 1]) {
    if (!relative || !*relative || relative[0] == '/') return -1;
    char copy[PATH_MAX];
    if (snprintf(copy, sizeof copy, "%s", relative) >= (int)sizeof copy) return -1;
    int fd = open(chat->workspace, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    char* component = copy, *slash;
    while ((slash = strchr(component, '/'))) {
        *slash = 0;
        if (!*component || !strcmp(component, ".") || !strcmp(component, "..")) goto fail;
        int next = openat(fd, component, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next < 0 && create && mkdirat(fd, component, 0700) == 0)
            next = openat(fd, component, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next < 0) goto fail;
        close(fd);
        fd = next;
        component = slash + 1;
    }
    if (!*component || !strcmp(component, ".") || !strcmp(component, "..") ||
        strlen(component) > NAME_MAX) goto fail;
    snprintf(leaf, NAME_MAX + 1, "%s", component);
    *parent = fd;
    return 0;
fail:
    close(fd);
    return -1;
}

static const char* tool_string(const JVal* arguments, const char* name, Buf* error) {
    const JVal* value = json_get(arguments, name);
    if (!value || value->type != J_STR || !value->len) {
        buf_printf(error, "%s must be a non-empty string", name);
        return NULL;
    }
    return value->str;
}

static int bounded_integer(const JVal* value, int fallback, int max, int* out) {
    if (!value) {
        *out = fallback;
        return 0;
    }
    if (value->type != J_NUM || value->num < 1 || value->num > max ||
        value->num != (int)value->num) return -1;
    *out = (int)value->num;
    return 0;
}

static char* read_file_tool(Chat* chat, const JVal* arguments, Buf* error) {
    const char* relative = tool_string(arguments, "path", error);
    char path[PATH_MAX];
    if (!relative || inside_workspace(chat, relative, path, 1)) {
        if (!error->n) buf_puts(error, "path must be inside the workspace and exist");
        return NULL;
    }
    FILE* file = fopen(path, "rb");
    if (!file) {
        buf_printf(error, "cannot read %s: %s", relative, strerror(errno));
        return NULL;
    }
    Buf raw = {0};
    char block[8192];
    size_t got;
    while ((got = fread(block, 1, sizeof block, file))) {
        buf_put(&raw, block, got);
        if (raw.n > MAX_EDIT_BYTES) break;
    }
    fclose(file);
    if (memchr(raw.p, 0, raw.n < 8192 ? raw.n : 8192)) {
        buf_printf(error, "%s is a binary file", relative);
        buf_free(&raw);
        return NULL;
    }
    int first, last = 0;
    if (bounded_integer(json_get(arguments, "start_line"), 1, INT_MAX, &first) ||
        (json_get(arguments, "end_line") &&
         bounded_integer(json_get(arguments, "end_line"), 1, INT_MAX, &last))) {
        buf_puts(error, "line bounds must be positive integers");
        buf_free(&raw);
        return NULL;
    }
    Buf result = {0};
    size_t line = 1, shown = 0, emitted = 0, bytes = 0;
    char* cursor = raw.p, *end = raw.p + raw.n;
    while (cursor < end) {
        char* nl = memchr(cursor, '\n', (size_t)(end - cursor));
        size_t n = nl ? (size_t)(nl - cursor) : (size_t)(end - cursor);
        if ((int)line >= first && (!last || (int)line <= last)) {
            if (bytes + n + 1 > MAX_READ_BYTES) break;
            buf_put(&result, cursor, n);
            buf_putc(&result, '\n');
            shown++;
            emitted = line;
            bytes += n + 1;
        }
        cursor += n + (nl ? 1 : 0);
        line++;
    }
    if (line == 1 && !raw.n) emitted = 0;
    size_t total = line - 1 + (raw.n && raw.p[raw.n - 1] != '\n' ? 1 : 0);
    if (!shown)
        buf_printf(&result, "[%s: no lines %d-%d of %zu]", relative, first,
                   last ? last : (int)total, total);
    else {
        Buf body = {0};
        buf_put(&body, result.p, result.n);
        buf_free(&result);
        buf_printf(&result, "[%s: lines %d-%zu of %zu]\n", relative, first,
                   emitted ? emitted : (size_t)first - 1, total);
        buf_put(&result, body.p, body.n);
        buf_free(&body);
        if (bytes >= MAX_READ_BYTES)
            buf_printf(&result, "\n[stopped at 48 KiB: read on with start_line=%zu]",
                       emitted + 1);
    }
    buf_free(&raw);
    char* value = str_dup_n(result.p ? result.p : "", result.n);
    buf_free(&result);
    return value;
}

static int skipped_directory(const char* name) {
    static const char* skipped[] = {".git", ".hg", ".svn", "node_modules", "__pycache__",
        ".venv", "venv", ".mypy_cache", ".pytest_cache", "build", "dist"};
    for (size_t i = 0; i < sizeof skipped / sizeof skipped[0]; i++)
        if (!strcmp(name, skipped[i])) return 1;
    return !strncmp(name, ".venv", 5);
}

static void search_directory(Chat* chat, const char* base, const char* relative_base,
                             const regex_t* expression, const char* glob, Buf* result,
                             int* matches, int* files) {
    if (*matches >= MAX_MATCHES) return;
    DIR* directory = opendir(base);
    if (!directory) return;
    struct dirent* entry;
    while ((entry = readdir(directory)) && *matches < MAX_MATCHES) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..") ||
            skipped_directory(entry->d_name)) continue;
        char path[PATH_MAX], relative[PATH_MAX];
        snprintf(path, sizeof path, "%s/%s", base, entry->d_name);
        snprintf(relative, sizeof relative, "%s%s%s", relative_base, *relative_base ? "/" : "", entry->d_name);
        struct stat metadata;
        if (lstat(path, &metadata)) continue;
        if (S_ISLNK(metadata.st_mode)) {
            char resolved[PATH_MAX];
            if (!realpath(path, resolved)) continue;
            size_t root_n = strlen(chat->workspace);
            if (strncmp(resolved, chat->workspace, root_n) ||
                (resolved[root_n] && resolved[root_n] != '/')) continue;
        }
        if (S_ISDIR(metadata.st_mode)) {
            search_directory(chat, path, relative, expression, glob, result, matches, files);
            continue;
        }
        if (!S_ISREG(metadata.st_mode)) continue;
        if (glob && *glob && fnmatch(glob, relative, FNM_PATHNAME) &&
            fnmatch(glob, entry->d_name, 0)) continue;
        (*files)++;
        if (!expression) {
            buf_puts(result, relative);
            buf_putc(result, '\n');
            (*matches)++;
            continue;
        }
        if (metadata.st_size > MAX_SEARCH_FILE_BYTES) continue;
        FILE* file = fopen(path, "rb");
        if (!file) continue;
        char line[32768];
        int number = 0;
        while (fgets(line, sizeof line, file) && *matches < MAX_MATCHES) {
            number++;
            line[strcspn(line, "\r\n")] = 0;
            if (!regexec(expression, line, 0, NULL, 0)) {
                size_t n = strnlen(line, MAX_LINE_CHARS);
                buf_printf(result, "%s:%d: ", relative, number);
                buf_put(result, line, n);
                buf_putc(result, '\n');
                (*matches)++;
            }
        }
        fclose(file);
    }
    closedir(directory);
}

static char* search_tool(Chat* chat, const JVal* arguments, Buf* error) {
    const JVal* pattern = json_get(arguments, "pattern");
    const JVal* glob = json_get(arguments, "glob");
    const JVal* relative = json_get(arguments, "path");
    if (!pattern || pattern->type != J_STR) {
        buf_puts(error, "pattern must be a string");
        return NULL;
    }

    const char* path_text = relative && relative->type == J_STR ? relative->str : ".";
    char path[PATH_MAX];
    if (inside_workspace(chat, path_text, path, 1)) {
        buf_puts(error, "path must be inside the workspace and exist");
        return NULL;
    }
    regex_t expression;
    int have_expression = pattern->len != 0;
    if (have_expression && regcomp(&expression, pattern->str, REG_EXTENDED)) {
        buf_puts(error, "the pattern is not a regular expression");
        return NULL;
    }
    Buf result = {0};
    int matches = 0, files = 0;
    search_directory(chat, path, !strcmp(path_text, ".") ? "" : path_text,
                     have_expression ? &expression : NULL,
                     glob && glob->type == J_STR ? glob->str : "", &result, &matches, &files);
    if (have_expression) regfree(&expression);
    if (!result.n)
        buf_printf(&result, "no %s (%d files looked at)", have_expression ? "match" : "file", files);
    if (matches >= MAX_MATCHES)
        buf_printf(&result, "[stopped at %d results: narrow the pattern, glob or path]\n", MAX_MATCHES);
    char* value = str_dup_n(result.p ? result.p : "", result.n);
    buf_free(&result);
    return value;
}

static char* planned_edit(Chat* chat, const JVal* arguments, Buf* error,
                          int* parent, char leaf[NAME_MAX + 1], mode_t* mode,
                          char** next_text, int* created) {
    const char* relative = tool_string(arguments, "path", error);
    const JVal* old_text = json_get(arguments, "old_text");
    const JVal* new_text = json_get(arguments, "new_text");
    if (!relative || !old_text || old_text->type != J_STR ||
        !new_text || new_text->type != J_STR) {
        if (!error->n) buf_puts(error, "old_text and new_text must be strings");
        return NULL;
    }
    if (new_text->len > MAX_EDIT_BYTES) {
        buf_puts(error, "new_text is too large");
        return NULL;
    }
    if (open_workspace_parent(chat, relative, 1, parent, leaf)) {
        buf_puts(error, "path must stay inside the workspace");
        return NULL;
    }
    struct stat metadata;
    if (!old_text->len) {
        if (!fstatat(*parent, leaf, &metadata, AT_SYMLINK_NOFOLLOW)) {
            buf_printf(error, "%s exists: give old_text to replace", relative);
            return NULL;
        }
        if (errno != ENOENT) {
            buf_printf(error, "cannot inspect %s: %s", relative, strerror(errno));
            return NULL;
        }
        *created = 1;
        *next_text = str_dup_n(new_text->str, new_text->len);
        return str_dup_n("", 0);
    }
    if (fstatat(*parent, leaf, &metadata, AT_SYMLINK_NOFOLLOW) ||
        !S_ISREG(metadata.st_mode)) {
        buf_printf(error, "%s does not exist", relative);
        return NULL;
    }
    if (metadata.st_size > MAX_EDIT_BYTES) {
        buf_printf(error, "%s is too large to edit", relative);
        return NULL;
    }
    int fd = openat(*parent, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        buf_printf(error, "cannot read %s: %s", relative, strerror(errno));
        return NULL;
    }
    Buf before = {0};
    char block[8192];
    ssize_t got;
    while ((got = read(fd, block, sizeof block)) > 0) buf_put(&before, block, (size_t)got);
    close(fd);
    char* at = NULL;
    char* found = before.p ? strstr(before.p, old_text->str) : NULL;
    if (found) at = strstr(found + old_text->len, old_text->str);
    if (!found || at) {
        buf_printf(error, found ? "old_text occurs more than once in %s" :
                   "old_text is not in %s: read the file again and copy it exactly", relative);
        buf_free(&before);
        return NULL;
    }
    Buf after = {0};
    buf_put(&after, before.p, (size_t)(found - before.p));
    buf_put(&after, new_text->str, new_text->len);
    buf_put(&after, found + old_text->len,
            before.n - (size_t)(found - before.p) - old_text->len);
    *next_text = str_dup_n(after.p ? after.p : "", after.n);
    *mode = metadata.st_mode & 0777;
    char* previous = str_dup_n(before.p ? before.p : "", before.n);
    buf_free(&after);
    buf_free(&before);
    return previous;
}

static char* edit_file_tool(Chat* chat, const JVal* arguments, Buf* error) {
    char leaf[NAME_MAX + 1];
    int parent = -1;
    mode_t mode = 0600;
    char* next = NULL, *before = NULL;
    int created = 0;
    before = planned_edit(chat, arguments, error, &parent, leaf, &mode, &next, &created);
    if (!before && !next) {
        if (parent >= 0) close(parent);
        return NULL;
    }
    char temporary[NAME_MAX + 20];
    snprintf(temporary, sizeof temporary, ".%s.%ld.tmp", leaf, (long)getpid());
    int fd = openat(parent, temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
    if (fd < 0 || write_all(fd, next, strlen(next)) || fsync(fd) ||
        close(fd) || renameat(parent, temporary, parent, leaf)) {
        if (fd >= 0) close(fd);
        unlinkat(parent, temporary, 0);
        buf_printf(error, "cannot write %s: %s", leaf, strerror(errno));
        close(parent);
        free(before);
        free(next);
        return NULL;
    }
    close(parent);
    const JVal* relative = json_get(arguments, "path");
    Buf done = {0};
    buf_printf(&done, "%s %s", created ? "created" : "edited",
               relative && relative->type == J_STR ? relative->str : leaf);
    char* result = str_dup_n(done.p, done.n);
    buf_free(&done);
    free(before);
    free(next);
    return result;
}

static char* clipped_output(const Buf* output) {
    if (output->n <= MAX_OUTPUT_BYTES) return str_dup_n(output->p ? output->p : "", output->n);
    Buf clipped = {0};
    size_t half = MAX_OUTPUT_BYTES / 2;
    buf_put(&clipped, output->p, half);
    buf_printf(&clipped, "\n[... %zu bytes left out ...]\n", output->n - 2 * half);
    buf_put(&clipped, output->p + output->n - half, half);
    char* result = str_dup_n(clipped.p, clipped.n);
    buf_free(&clipped);
    return result;
}

static void kill_process_group(pid_t pid) {
    if (killpg(pid, SIGKILL) && errno != ESRCH) kill(pid, SIGKILL);
}

static void one_line_preview(const char* text, char* out, size_t limit) {
    size_t i = 0;
    for (const char* p = text; *p && i + 1 < limit; p++)
        out[i++] = (*p == '\n' || *p == '\r' || *p == '\t') ? ' ' : *p;
    out[i] = 0;
}

static char* run_command_tool(Chat* chat, const JVal* arguments, Buf* error) {
    const char* command = tool_string(arguments, "command", error);
    if (!command) return NULL;
    int timeout = DEFAULT_TIMEOUT;
    const JVal* timeout_value = json_get(arguments, "timeout");
    if (timeout_value &&
        bounded_integer(timeout_value, DEFAULT_TIMEOUT, MAX_TIMEOUT, &timeout)) {
        buf_printf(error, "timeout must be an integer from 1 to %d", MAX_TIMEOUT);
        return NULL;
    }
    int descriptors[2];
    if (pipe(descriptors)) {
        buf_printf(error, "cannot create command pipe: %s", strerror(errno));
        return NULL;
    }
    char *const argv[] = {"/bin/sh", "-c", (char *)command, NULL};
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    pid_t child = 0;
    int spawn_error = posix_spawn_file_actions_init(&actions);
    if (spawn_error) {
        close(descriptors[0]); close(descriptors[1]);
        buf_printf(error, "cannot start command: %s", strerror(spawn_error));
        return NULL;
    }
    spawn_error = posix_spawnattr_init(&attributes);
    if (spawn_error) {
        posix_spawn_file_actions_destroy(&actions);
        close(descriptors[0]); close(descriptors[1]);
        buf_printf(error, "cannot start command: %s", strerror(spawn_error));
        return NULL;
    }
    spawn_error = posix_spawn_file_actions_addclose(&actions, descriptors[0]);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, descriptors[1], STDOUT_FILENO);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, descriptors[1], STDERR_FILENO);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addclose(&actions, descriptors[1]);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addchdir_np(&actions, chat->workspace);
#pragma clang diagnostic pop
    if (!spawn_error) spawn_error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (!spawn_error) spawn_error = posix_spawnattr_setpgroup(&attributes, 0);
    if (!spawn_error) spawn_error = posix_spawn(&child, argv[0], &actions, &attributes, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    if (spawn_error) {
        close(descriptors[0]); close(descriptors[1]);
        buf_printf(error, "cannot start command: %s", strerror(spawn_error));
        return NULL;
    }
    close(descriptors[1]);
    char preview[192];
    one_line_preview(command, preview, sizeof preview);
    printf("  [run_command] start: %s\n", preview);
    fflush(stdout);
    Buf output = {0};
    int status = 0, ended = 0, timed_out = 0;
    time_t deadline = time(NULL) + timeout;
    while (!ended) {
        struct pollfd poller = {descriptors[0], POLLIN, 0};
        int ready = poll(&poller, 1, 250);
        if (ready > 0) {
            char block[4096];
            ssize_t got = read(descriptors[0], block, sizeof block);
            if (got > 0) {
                if (output.n + (size_t)got <= MAX_OUTPUT_BYTES * 4)
                    buf_put(&output, block, (size_t)got);
                fwrite(block, 1, (size_t)got, stdout);    /* the terminal sees it as it arrives */
                fflush(stdout);
            }
        }
        pid_t child_status = waitpid(child, &status, WNOHANG);
        ended = child_status == child;
        if (!ended && time(NULL) >= deadline) {
            timed_out = 1;
            kill_process_group(child);
            waitpid(child, &status, 0);
            ended = 1;
        }
    }
    if (!timed_out) {
        char rest[4096];
        ssize_t got;
        while ((got = read(descriptors[0], rest, sizeof rest)) > 0) {
            if (output.n + (size_t)got <= MAX_OUTPUT_BYTES * 4)
                buf_put(&output, rest, (size_t)got);
            fwrite(rest, 1, (size_t)got, stdout);
            fflush(stdout);
        }
    }
    close(descriptors[0]);
    char* clipped = clipped_output(&output);
    Buf result = {0};
    if (timed_out) buf_printf(&result, "timed out after %d s\n", timeout);
    else buf_printf(&result, "exit code %d\n",
                    WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status));
    buf_puts(&result, clipped);
    free(clipped);
    buf_free(&output);
    char* text = str_dup_n(result.p, result.n);
    buf_free(&result);
    /* The output was streamed between the markers; only the status line is new. */
    printf("  [run_command] %.*s\n", (int)strcspn(text, "\n"), text);
    fflush(stdout);
    fputs("  [run_command] end\n", stdout);
    fflush(stdout);
    return text;
}

static char* approval_summary(const char* name, const JVal* arguments) {
    Buf summary = {0};
    if (!strcmp(name, "edit_file")) {
        const JVal* path = json_get(arguments, "path");
        buf_printf(&summary, "edit %s", path && path->type == J_STR ? path->str : "?");
    } else {
        const JVal* command = json_get(arguments, "command");
        buf_printf(&summary, "run: %s", command && command->type == J_STR ? command->str : "?");
    }

    char* text = str_dup_n(summary.p, summary.n);
    buf_free(&summary);
    return text;
}

static char* edit_diff(Chat* chat, const JVal* arguments, Buf* error) {
    char leaf[NAME_MAX + 1];
    int parent = -1;
    mode_t mode = 0600;
    char* next = NULL, *before = NULL;
    int created = 0;
    before = planned_edit(chat, arguments, error, &parent, leaf, &mode, &next, &created);
    if (parent >= 0) close(parent);
    if (!before || !next) {
        free(before); free(next);
        return NULL;
    }
    Buf diff = {0};
    buf_printf(&diff, "a/%s -> b/%s\n", leaf, leaf);
    char* old_line = before, *new_line = next;
    while ((old_line && *old_line) || (new_line && *new_line)) {
        char* old_end = old_line ? strchr(old_line, '\n') : NULL;
        char* new_end = new_line ? strchr(new_line, '\n') : NULL;
        size_t old_n = old_end ? (size_t)(old_end - old_line) : (old_line ? strlen(old_line) : 0);
        size_t new_n = new_end ? (size_t)(new_end - new_line) : (new_line ? strlen(new_line) : 0);
        if (old_n != new_n || memcmp(old_line ? old_line : "",
                                     new_line ? new_line : "", old_n < new_n ? old_n : new_n)) {
            if (old_n) {
                buf_putc(&diff, '-'); put_printable(&diff, old_line, old_n); buf_putc(&diff, '\n');
            }
            if (new_n) {
                buf_putc(&diff, '+'); put_printable(&diff, new_line, new_n); buf_putc(&diff, '\n');
            }
        }
        old_line = old_end ? old_end + 1 : NULL;
        new_line = new_end ? new_end + 1 : NULL;
        if (diff.n >= 4000) {
            buf_puts(&diff, "[diff truncated at 4000 bytes]\n");
            break;
        }
    }
    free(before); free(next);
    char* result = str_dup_n(diff.p ? diff.p : "", diff.n);
    buf_free(&diff);
    return result;
}

static int terminal_approval(Chat* chat, const char* name, const char* summary,
                             const char* detail) {
    if (chat->approve_all ||
        (!strcmp(name, "edit_file") && chat->approved_edits) ||
        (!strcmp(name, "run_command") && chat->approved_commands)) return 1;
    if (!chat->interactive) return 0;
    if (detail && *detail) {
        fputs("  ", stdout);
        print_safe(detail);
    }
    fputs("  ", stdout);
    print_safe(summary);
    printf("\n  approve? [y]es / [n]o / [a]lways%s: ",
           !strcmp(name, "run_command") ? " / [s]uspend" : "");
    fflush(stdout);
    char answer[32];
    if (!fgets(answer, sizeof answer, stdin)) return 0;
    if (answer[0] == 'a') {
        if (!strcmp(name, "edit_file")) chat->approved_edits = 1;
        else chat->approved_commands = 1;
        return 1;
    }
    return answer[0] == 'y' ? 1 : answer[0] == 's' && !strcmp(name, "run_command") ? 2 : 0;
}

static int gateway_approval(Chat* chat, const char* name, const char* summary,
                            const char* detail, int terminal_too) {
    if (!chat->session[0]) return 0;
    Buf request = {0};
    buf_puts(&request, "{\"v\":1,\"op\":\"approval.request\",\"conversation\":");
    json_put_str(&request, chat->session);
    buf_puts(&request, ",\"tool\":");
    json_put_str(&request, name);
    buf_puts(&request, ",\"summary\":");
    json_put_str(&request, summary);
    if (detail && *detail) {
        buf_puts(&request, ",\"detail\":");
        json_put_str(&request, detail);
    }
    buf_puts(&request, ",\"can_suspend\":");
    buf_puts(&request, !strcmp(name, "run_command") ? "true" : "false");
    buf_putc(&request, '}');
    int fd = native_connect(chat);
    if (fd < 0 || native_send(fd, request.p, request.n)) {
        buf_free(&request);
        if (fd >= 0) close(fd);
        fprintf(stderr, "moirai-chat: the gateway would not take the approval question\n");
        return 0;
    }
    buf_free(&request);
    fputs("  [waiting for an answer from the dashboard]\n", stdout);
    fflush(stdout);
    char approval_id[32] = {0};
    int detail_shown = 0;
    while (1) {
        JVal* frame = NULL;
        if (terminal_too && chat->interactive) {
            fputs("  [y]es / [n]o / [a]lways: ", stdout);
            fflush(stdout);
            struct pollfd items[2] = {{fd, POLLIN, 0}, {STDIN_FILENO, POLLIN, 0}};
            int ready = poll(items, 2, 250);
            if (ready > 0 && items[1].revents & POLLIN) {
                char answer[4096];
                if (fgets(answer, sizeof answer, stdin) && approval_id[0]) {
                    if (answer[0] == '/') {
                        snprintf(chat->deferred_input, sizeof chat->deferred_input, "%s", answer);
                        Buf decide = {0};
                        buf_puts(&decide, "{\"v\":1,\"op\":\"approval.decide\",\"id\":");
                        json_put_str(&decide, approval_id);
                        buf_puts(&decide, ",\"decision\":\"withdraw\",\"by\":\"terminal\"}");
                        JVal* reply = native_unary(chat, decide.p);
                        buf_free(&decide);
                        const JVal* approval = json_get(reply, "approval");
                        if (!approval) approval = json_get(json_get(reply, "error"), "approval");
                        const JVal* state = json_get(approval, "state");
                        int result = streq(state, "approved") ? 1 : streq(state, "suspend") ? 2 : 0;
                        json_free(reply);
                        close(fd);
                        return result;
                    }
                    const char* wire = answer[0] == 'a' || answer[0] == 'y' ? "approve" :
                                       answer[0] == 's' && !strcmp(name, "run_command") ? "suspend" : "deny";
                    Buf decide = {0};
                    buf_puts(&decide, "\"id\":");
                    json_put_str(&decide, approval_id);
                    buf_puts(&decide, ",\"decision\":");
                    json_put_str(&decide, wire);
                    buf_puts(&decide, ",\"by\":\"terminal\"");
                    JVal* reply = unary(chat, "approval.decide", decide.p);
                    buf_free(&decide);
                    if (reply) {
                        const JVal* approval = json_get(reply, "approval");
                        const JVal* state = json_get(approval, "state");
                        int result = streq(state, "approved") ? 1 : streq(state, "suspend") ? 2 : 0;
                        json_free(reply);
                        close(fd);
                        return result;
                    }
                }
            }
            if (ready <= 0 || !(items[0].revents & POLLIN)) continue;
        }
        frame = native_frame(fd);
        if (!frame) break;
        const JVal* event = json_get(frame, "event");
        if (streq(event, "pending")) {
            const JVal* approval = json_get(frame, "approval");
            const JVal* id = json_get(approval, "id");
            if (id && id->type == J_STR)
                snprintf(approval_id, sizeof approval_id, "%s", id->str);
            if (detail && *detail && !detail_shown) {
                fputs("  ", stdout);
                print_safe(detail);
                detail_shown = 1;
            }
        }
        if (streq(event, "decided")) {
            const JVal* approval = json_get(frame, "approval");
            const JVal* state = json_get(approval, "state");
            int result = streq(state, "approved") ? 1 :
                         streq(state, "suspend") ? 2 : 0;
            json_free(frame);
            close(fd);
            return result;
        }
        if (streq(event, "error")) {
            json_free(frame);
            break;
        }
        json_free(frame);
    }
    close(fd);
    return 0;
}

static char* call_tool(Chat* chat, const ToolCall* call) {
    Buf error = {0};
    JVal* arguments = json_parse(call->arguments.p, call->arguments.n);
    char* result = NULL;
    if (!arguments || arguments->type != J_OBJ) {
        buf_puts(&error, "the arguments must be a JSON object");
    } else if (!strcmp(call->name, "memory_status")) {
        JVal* reply = unary(chat, "session.current", NULL);
        if (!reply) buf_puts(&error, "the gateway's memory is not available");
        else {
            const JVal* session = json_get(reply, "session");
            const JVal* memory = json_get(session, "memory");
            Buf text = {0};
            json_put_value(&text, memory);
            result = str_dup_n(text.p, text.n);
            buf_free(&text);
            json_free(reply);
        }
    } else if (!strcmp(call->name, "read_file")) {
        static const char* allowed[] = {"path", "start_line", "end_line"};
        for (size_t i = 0; i < arguments->count; i++) {
            int known = 0;
            for (size_t j = 0; j < sizeof allowed / sizeof allowed[0]; j++)
                known |= !strcmp(arguments->keys[i], allowed[j]);
            if (!known) {
                buf_printf(&error, "unknown argument %s", arguments->keys[i]);
                break;
            }
        }
        if (!error.n) result = read_file_tool(chat, arguments, &error);
    } else if (!strcmp(call->name, "search")) {
        static const char* allowed[] = {"pattern", "glob", "path"};
        for (size_t i = 0; i < arguments->count; i++) {
            int known = 0;
            for (size_t j = 0; j < sizeof allowed / sizeof allowed[0]; j++)
                known |= !strcmp(arguments->keys[i], allowed[j]);
            if (!known) {
                buf_printf(&error, "unknown argument %s", arguments->keys[i]);
                break;
            }
        }
        if (!error.n) result = search_tool(chat, arguments, &error);
    } else if ((!strcmp(call->name, "edit_file") || !strcmp(call->name, "run_command")) &&
               chat->read_only) {
        buf_printf(&error, "there is no tool %s in read-only mode", call->name);
    } else if (!strcmp(call->name, "edit_file")) {
        static const char* allowed[] = {"path", "old_text", "new_text"};
        for (size_t i = 0; i < arguments->count; i++) {
            int known = 0;
            for (size_t j = 0; j < sizeof allowed / sizeof allowed[0]; j++)
                known |= !strcmp(arguments->keys[i], allowed[j]);
            if (!known) buf_printf(&error, "unknown argument %s", arguments->keys[i]);
        }
        if (error.n) goto done;
        char* detail = edit_diff(chat, arguments, &error);
        if (!detail) goto done;
        char* summary = approval_summary(call->name, arguments);
        int decision = chat->approvals == 1 || chat->approvals == 2 ?
                       gateway_approval(chat, call->name, summary, detail,
                                        chat->approvals == 2 && chat->interactive) :
                       terminal_approval(chat, call->name, summary, detail);
        free(summary);
        if (decision) result = edit_file_tool(chat, arguments, &error);
        else buf_puts(&error, "not approved");
        free(detail);
    } else if (!strcmp(call->name, "run_command")) {
        static const char* allowed[] = {"command", "timeout", "suspend"};
        for (size_t i = 0; i < arguments->count; i++) {
            int known = 0;
            for (size_t j = 0; j < sizeof allowed / sizeof allowed[0]; j++)
                known |= !strcmp(arguments->keys[i], allowed[j]);
            if (!known) buf_printf(&error, "unknown argument %s", arguments->keys[i]);
        }
        if (error.n) goto done;
        int timeout = DEFAULT_TIMEOUT;
        if (bounded_integer(json_get(arguments, "timeout"),
                            DEFAULT_TIMEOUT, MAX_TIMEOUT, &timeout)) {
            buf_printf(&error, "timeout must be an integer from 1 to %d", MAX_TIMEOUT);
            goto done;
        }
        char* summary = approval_summary(call->name, arguments);
        int decision = chat->approvals == 1 || chat->approvals == 2 ?
                       gateway_approval(chat, call->name, summary, NULL,
                                        chat->approvals == 2 && chat->interactive) :
                       terminal_approval(chat, call->name, summary, NULL);
        free(summary);
        int suspend_requested = 0;
        const JVal* requested = json_get(arguments, "suspend");
        if (requested && requested->type == J_BOOL) suspend_requested = requested->boolean;
        if (decision == 1 && suspend_requested && chat->suspend == 0) {
            JVal* session_reply = unary(chat, "session.current", NULL);
            const JVal* session = session_reply ? json_get(session_reply, "session") : NULL;
            const JVal* memory = json_get(session, "memory");
            const JVal* level = json_get(memory, "level");
            if (streq(level, "warning") || streq(level, "critical")) decision = 2;
            json_free(session_reply);
        } else if (decision == 1 && suspend_requested && chat->suspend == 1 && chat->interactive) {
            printf("  stop the model while this command runs? [y/N]: ");
            fflush(stdout);
            char answer[16];
            if (fgets(answer, sizeof answer, stdin) && (answer[0] == 'y' || answer[0] == 'Y'))
                decision = 2;
        }
        if (decision == 2) {
            Buf suspend = {0};
            buf_puts(&suspend, "\"id\":");
            json_put_str(&suspend, chat->session);
            JVal* suspended = unary(chat, "conversation.suspend", suspend.p);
            buf_free(&suspend);
            if (suspended) {
                puts("  [stopped the model while the command runs]");
                json_free(suspended);
                result = run_command_tool(chat, arguments, &error);
            } else {
                buf_puts(&error, "could not suspend the model");
            }
        } else if (decision) result = run_command_tool(chat, arguments, &error);
        else buf_puts(&error, "not approved");
    } else {
        buf_printf(&error, "there is no tool %s", call->name);
    }
done:
    json_free(arguments);
    if (!result) {
        Buf failure = {0};
        buf_puts(&failure, "error: ");
        buf_put(&failure, error.p ? error.p : "the tool failed",
                error.n ? error.n : strlen("the tool failed"));
        result = str_dup_n(failure.p, failure.n);
        buf_free(&failure);
        if (!strcmp(call->name, "run_command")) {
            /* It never ran, so no markers: show the call and its error only. */
            printf("\n  [run_command %s]\n    %s\n", call->arguments.p, result);
            fflush(stdout);
        }
    }
    buf_free(&error);
    return result;
}

static void tool_request(Chat* chat, Buf* request, const ToolCall* calls, size_t n_calls,
                         int stopped) {
    buf_puts(request, "{\"v\":1,\"op\":\"turn\",\"model\":");
    json_put_str(request, chat->model);
    buf_puts(request, ",\"conversation\":");
    json_put_str(request, chat->session);
    if (chat->no_thinking) buf_puts(request, ",\"thinking\":false");
    buf_puts(request, ",\"input\":{\"role\":\"tool_results\",\"results\":[");
    for (size_t i = 0; i < n_calls; i++) {
        if (i) buf_putc(request, ',');
        char* result = call_tool(chat, &calls[i]);
        if (strcmp(calls[i].name, "run_command")) {    /* run_command shows itself, so its result sits between its markers */
            printf("\n  [%s ", calls[i].name);
            fputs(calls[i].arguments.p, stdout);
            printf("]\n    %s\n", result);
        }
        buf_puts(request, "{\"call\":");
        json_put_str(request, calls[i].id);
        buf_puts(request, ",\"content\":");
        json_put_str(request, stopped ? "error: stopped by the client" : result);
        buf_putc(request, '}');
        free(result);
    }
    buf_puts(request, "]}");
    if (client_tools_on(chat)) {
        buf_puts(request, ",\"tools\":");
        native_tool_definitions(request, chat);
    }
    buf_putc(request, '}');
}

static int choose_model(Chat* chat) {
    if (chat->model && chat->client_tools_known) return 0;
    JVal* reply = list_models(chat);
    if (!reply) return -1;
    const JVal* models = json_get(reply, "models");
    if (!chat->model) {
        const JVal* model = json_get(reply, "default");
        if ((!model || model->type != J_STR || !model->len) &&
                models && models->type == J_ARR && models->count)
            model = json_get(models->items[0], "id");
        if (!model || model->type != J_STR) {
            fprintf(stderr, "moirai-chat: the gateway serves no model\n");
            json_free(reply);
            return -1;
        }
        chat->model = str_dup_n(model->str, model->len);
    }
    const JVal* selected = NULL;
    for (size_t i = 0; models && models->type == J_ARR && i < models->count; i++) {
        const JVal* id = json_get(models->items[i], "id");
        if (id && id->type == J_STR && !strcmp(id->str, chat->model)) {
            selected = models->items[i];
            break;
        }
    }
    if (!selected) {
        fprintf(stderr, "moirai-chat: the gateway has no model %s\n", chat->model);
        json_free(reply);
        return -1;
    }
    set_model_capabilities(chat, selected);
    json_free(reply);
    return 0;
}

static void print_models(Chat* chat) {
    JVal* reply = list_models(chat);
    if (!reply) return;
    const JVal* models = json_get(reply, "models");
    for (size_t i = 0; models && models->type == J_ARR && i < models->count; i++) {
        const JVal* id = json_get(models->items[i], "id");
        if (id && id->type == J_STR)
            printf("%s%s\n", id->str,
                   chat->model && !strcmp(chat->model, id->str) ? "  (current)" : "");
    }
    json_free(reply);
}

static int print_conversations(Chat* chat, int limit) {
    Buf extra = {0};
    buf_printf(&extra, "\"limit\":%d", limit);
    JVal* reply = unary(chat, "conversation.list", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    const JVal* conversations = json_get(reply, "conversations");
    for (size_t i = 0; conversations && conversations->type == J_ARR && i < conversations->count; i++) {
        const JVal* item = conversations->items[i];
        const JVal* id = json_get(item, "id");
        const JVal* active = json_get(item, "active");
        const JVal* title = json_get(item, "title");
        const JVal* model = json_get(item, "model");
        const JVal* messages = json_get(item, "messages");
        if (!id || id->type != J_STR) continue;
        const char* label = title && title->type == J_STR && title->len ? title->str : "";
        printf("%s  %-6s %4d msg  %-30s  %s\n", id->str,
               active && active->boolean ? "open" : "closed",
               messages && messages->type == J_NUM ? (int)messages->num : 0,
               model && model->type == J_STR ? model->str : "",
               label);
    }
    json_free(reply);
    return 0;
}

static int resolve_session(Chat* chat, const char* prefix) {
    size_t n = strlen(prefix);
    if (!n || n > SESSION_ID_LEN) return -1;
    for (char* p = (char*)prefix; *p; p++)
        if (!isxdigit((unsigned char)*p)) return -1;
    Buf extra = {0};
    buf_puts(&extra, "\"limit\":500");
    JVal* reply = unary(chat, "conversation.list", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    const JVal* conversations = json_get(reply, "conversations");
    const char* found = NULL;
    size_t matches = 0;
    for (size_t i = 0; conversations && i < conversations->count; i++) {
        const JVal* id = json_get(conversations->items[i], "id");
        if (id && id->type == J_STR && id->len >= n &&
            !strncasecmp(prefix, id->str, n)) {
            found = id->str;
            matches++;
        }
    }
    if (matches != 1) {
        fprintf(stderr, "moirai-chat: %s conversation prefix %s\n",
                matches ? "ambiguous" : "no", prefix);
        json_free(reply);
        return -1;
    }
    snprintf(chat->session, sizeof chat->session, "%s", found);
    json_free(reply);
    return 0;
}

static JVal* get_history(Chat* chat) {
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_str(&extra, chat->session);
    JVal* reply = unary(chat, "conversation.get", extra.p);
    buf_free(&extra);
    if (!reply) return NULL;
    const JVal* messages = json_get(reply, "messages");
    int valid = messages && messages->type == J_ARR;
    for (size_t i = 0; valid && i < messages->count; i++)
        valid = json_str(json_get(messages->items[i], "role")) && json_str(json_get(messages->items[i], "content"));
    if (valid) return reply;
    fprintf(stderr, "moirai-chat: invalid conversation history\n");
    json_free(reply);
    return NULL;
}

typedef struct {
    const char* at;
    const char* end;
    int thinking;
    int explicit_channels;
} SavedMessage;

static const char* saved_marker(const char* at, const char* end, Str marker) {
    for (;;) {
        const char* cut = memmem(at, end - at, marker.p, marker.n);
        if (!cut || cut == at || !strchr("`'\"", cut[-1])) return cut;
        at = cut + marker.n;
        if (marker.p[1] == '/' && (at == end || *at != cut[-1])) return cut;
    }
}

/* Only saved assistant messages need splitting. The opening marker may have
 * been part of the prompt, but a pair quoted inside an answer is ordinary text. */
static SavedMessage saved_message(const JVal* message) {
    const JVal* content = json_get(message, "content");
    SavedMessage out = {content->str, content->str + content->len, 0, 0};
    if (!streq(json_get(message, "role"), "assistant")) return out;
    if (content->len >= sizeof("<think>") - 1 && !memcmp(out.at, LIT("<think>"))) {
        out.explicit_channels = out.thinking = 1;
        out.at += sizeof("<think>") - 1;
    } else {
        const char* close = saved_marker(out.at, out.end, STR("</think>"));
        out.thinking = close && !memmem(out.at, close - out.at, LIT("<think>"));
    }
    return out;
}

static Str saved_piece(SavedMessage* message, const Chat* chat) {
    Str marker = message->thinking ? STR("</think>") : STR("<think>");
    const char* start = message->at;
    const char* cut = message->thinking || message->explicit_channels
        ? saved_marker(start, message->end, marker) : NULL;
    int hidden = message->thinking && chat->hide_reasoning;
    message->at = cut ? cut + marker.n : message->end;
    if (message->thinking)
        while (message->at < message->end && *message->at == '\n') message->at++;
    message->thinking = !message->thinking;
    return (Str){start, hidden ? 0 : (size_t)((cut ? cut : message->end) - start)};
}

typedef enum { CHAT_EMPTY, CHAT_REASONING, CHAT_TEXT } ChatChannel;

static void print_piece(const Chat* chat, ChatChannel* last, ChatChannel channel, Str piece) {
    if (!piece.n) return;
    if (channel != *last) {
        if (*last == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
        if (*last != CHAT_EMPTY) putchar('\n');
        if (channel == CHAT_REASONING && chat->color) fputs("\033[90m", stdout);
        *last = channel;
    }
    fwrite(piece.p, 1, piece.n, stdout);
}

static void print_message(const Chat* chat, const JVal* message) {
    const JVal* role = json_get(message, "role");
    SavedMessage shown = saved_message(message);
    const char* who = streq(role, "assistant") ? "model" : streq(role, "user") ? "you" : role->str;
    printf("%s> ", who);
    ChatChannel last = CHAT_EMPTY;
    while (shown.at < shown.end) {
        ChatChannel channel = shown.thinking ? CHAT_REASONING : CHAT_TEXT;
        print_piece(chat, &last, channel, saved_piece(&shown, chat));
    }
    if (last == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
    putchar('\n');
}

static int show_history(Chat* chat, int count) {
    if (!chat->session[0]) {
        fprintf(stderr, "moirai-chat: send a message first\n");
        return -1;
    }
    JVal* reply = get_history(chat);
    if (!reply) return -1;
    const JVal* messages = json_get(reply, "messages");
    size_t start = count > 0 && messages->count > (size_t)count ?
        messages->count - (size_t)count : 0;
    for (size_t i = start; i < messages->count; i++)
        print_message(chat, messages->items[i]);
    const JVal* model = json_get(reply, "model");
    if (model && model->type == J_STR && (!chat->model || strcmp(chat->model, model->str))) {
        free(chat->model);
        chat->model = str_dup_n(model->str, model->len);
        chat->client_tools_known = 0;
    }
    json_free(reply);
    return 0;
}

static int release(Chat* chat, int force) {
    if (!chat->session[0] || (!force && chat->keep)) return 0;
    if (!chat->session_active) {
        if (force) chat->session[0] = 0;
        return 0;
    }
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_str(&extra, chat->session);
    JVal* reply = unary(chat, "conversation.release", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    json_free(reply);
    chat->session[0] = 0;
    chat->session_active = 0;
    return 0;
}

static int set_title(Chat* chat, const char* title) {
    if (!chat->session[0]) {
        fprintf(stderr, "moirai-chat: send a message first\n");
        return -1;
    }
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_str(&extra, chat->session);
    buf_puts(&extra, ",\"title\":");
    json_put_str(&extra, title);
    JVal* reply = unary(chat, "conversation.title", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    json_free(reply);
    puts("title set");
    return 0;
}

typedef struct {
    Chat* chat;
    int fd;
    int active;
    int terminal;
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t changed;
} CompactEvents;

static void compact_events_ended(CompactEvents* events) {
    pthread_mutex_lock(&events->lock);
    events->terminal = 1;
    pthread_cond_signal(&events->changed);
    pthread_mutex_unlock(&events->lock);
}

static void* compact_events_run(void* arg) {
    CompactEvents* events = arg;
    ChatFrame frame;
    chatframe_init(&frame, events->fd, MAX_FRAME_BYTES);
    int channel = 0; /* 1 reasoning, 2 summary */
    for (;;) {
        if (chatframe_read(&frame) != CF_DONE) break;
        size_t length;
        const unsigned char* body = chatframe_body(&frame, &length);
        JVal* message = body ? json_parse((const char*)body, length) : NULL;
        chatframe_reset(&frame);
        if (!message) break;
        const char* event = json_str(json_get(message, "event"));
        const char* type = json_str(json_get(message, "type"));
        const char* purpose = json_str(json_get(message, "purpose"));
        if (event && !strcmp(event, "gateway") && type && purpose &&
            !strcmp(purpose, "compaction") &&
            (!strcmp(type, "reasoning") || !strcmp(type, "text"))) {
            const JVal* text = json_get(message, "text");
            if (text && text->type == J_STR && text->len) {
                int next = !strcmp(type, "reasoning") ? 1 : 2;
                if (next == 1 && events->chat->hide_reasoning) {
                    json_free(message);
                    continue;
                }
                if (channel != next) {
                    if (channel) {
                        if (channel == 1 && events->chat->color) fputs("\033[0m", stdout);
                        putchar('\n');
                    }
                    printf("\n  [compacting: %s]\n", next == 1 ? "reasoning" : "summary");
                    if (next == 1 && events->chat->color) fputs("\033[90m", stdout);
                    channel = next;
                }
                fwrite(text->str, 1, text->len, stdout);
                fflush(stdout);
            }
        }
        int done = event && !strcmp(event, "gateway") && type &&
                   !strcmp(type, "compaction_progress") &&
                   (streq(json_get(message, "phase"), "done") ||
                    streq(json_get(message, "phase"), "failed"));
        json_free(message);
        if (done) break;
    }
    if (channel) {
        if (channel == 1 && events->chat->color) fputs("\033[0m", stdout);
        putchar('\n');
        fflush(stdout);
    }
    chatframe_reset(&frame);
    compact_events_ended(events);
    return NULL;
}

static void compact_events_start(Chat* chat, CompactEvents* events) {
    int fd = native_connect(chat);
    if (fd < 0) return;
    Buf request = {0};
    buf_puts(&request, "{\"v\":1,\"op\":\"events.subscribe\",\"conversation\":");
    json_put_string(&request, chat->session, strlen(chat->session));
    buf_putc(&request, '}');
    if (native_send(fd, request.p, request.n)) {
        close(fd);
        buf_free(&request);
        return;
    }
    buf_free(&request);
    JVal* first = native_frame(fd);
    if (!first || !streq(json_get(first, "event"), "subscribed")) {
        json_free(first);
        close(fd);
        return;
    }
    json_free(first);
    events->chat = chat;
    events->fd = fd;
    pthread_mutex_init(&events->lock, NULL);
    pthread_cond_init(&events->changed, NULL);
    if (pthread_create(&events->thread, NULL, compact_events_run, events) != 0) {
        pthread_cond_destroy(&events->changed);
        pthread_mutex_destroy(&events->lock);
        close(fd);
        return;
    }
    events->active = 1;
}

static void compact_events_finish(CompactEvents* events, int compacted) {
    if (!events->active) return;
    pthread_mutex_lock(&events->lock);
    if (compacted && !events->terminal) {
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += 2;
        while (!events->terminal) {
            int result = pthread_cond_timedwait(&events->changed, &events->lock, &until);
            if (result == ETIMEDOUT) break;
        }
    }
    pthread_mutex_unlock(&events->lock);
    shutdown(events->fd, SHUT_RDWR);
    pthread_join(events->thread, NULL);
    close(events->fd);
    pthread_cond_destroy(&events->changed);
    pthread_mutex_destroy(&events->lock);
    events->active = 0;
}

static int compact(Chat* chat) {
    CompactEvents events = {0};
    if (!chat->session[0]) {
        fprintf(stderr, "moirai-chat: send a message first\n");
        return -1;
    }
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_str(&extra, chat->session);
    puts("compacting conversation...");
    fflush(stdout);
    compact_events_start(chat, &events);
    JVal* reply = unary(chat, "conversation.compact", extra.p);
    buf_free(&extra);
    if (!reply) {
        compact_events_finish(&events, 0);
        return -1;
    }
    const JVal* status = json_get(reply, "status");
    int compacted = status && status->type == J_STR && !strcmp(status->str, "compacted");
    compact_events_finish(&events, compacted);
    if (compacted)
        puts("conversation compacted");
    else
        puts("nothing to compact: recent messages are already retained");
    json_free(reply);
    return 0;
}

static int fork_conversation_command(Chat* chat) {
    if (!chat->session[0]) {
        fprintf(stderr, "moirai-chat: send a message first\n");
        return -1;
    }
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_str(&extra, chat->session);
    puts("forking conversation...");
    fflush(stdout);
    JVal* reply = unary(chat, "conversation.fork", extra.p);
    buf_free(&extra);
    if (!reply) {
        /* A fork releases the source before cloning it. On a publication
         * failure the conversation is still resumable, but is no longer
         * active in the gateway. */
        JVal* current = unary(chat, "session.current", "");
        const JVal* session = current ? json_get(current, "session") : NULL;
        if (current && (!session || session->type == J_NULL))
            chat->session_active = 0;
        json_free(current);
        return -1;
    }
    const JVal* id = json_get(reply, "conversation_id");
    if (!id || id->type != J_STR || id->len != SESSION_ID_LEN) {
        json_free(reply);
        fprintf(stderr, "moirai-chat: the gateway returned no fork ID\n");
        return -1;
    }
    snprintf(chat->session, sizeof chat->session, "%s", id->str);
    chat->session_active = 0;
    if (remember_workspace(chat))
        fprintf(stderr, "moirai-chat: workspace preference was not saved: %s\n",
                strerror(errno));
    const JVal* mode = json_get(reply, "mode");
    printf("conversation %s%s\n", chat->session,
           streq(mode, "state") ? " (copy-on-write state)" : " (replay fallback)");
    json_free(reply);
    return 0;
}

/* A turn, driven without blocking: the gateway connection stays O_NONBLOCK
 * and every phase is advanced one chatframe step at a time from the main
 * poll() loop, so the web server is serviced between frames. The synchronous
 * tool round (approvals, run_command) still runs to completion inside
 * handle_frame(); it is terminal-only in this phase. */
typedef enum { TURN_WRITE = 0, TURN_READ } TurnPhase;

typedef struct {
    int fd; /* gateway connection for the current round, -1 when none */
    ChatFrame frame;
    TurnPhase phase;
    Buf request; /* owned payload for the current round; borrowed by frame until written */
    int first_round;
    int round;
    ChatChannel channel;
    char progress_phase[32];
    int progress_part;
    int replay_line;
    ToolCall calls[32];
    size_t n_calls;
    Buf provisional;
    ChatChannel provisional_previous;
    int provisional_saved;
} TurnState;

static void turn_free(TurnState* t) {
    if (t->fd >= 0) close(t->fd);
    chatframe_reset(&t->frame);
    buf_free(&t->request);
    for (size_t i = 0; i < t->n_calls; i++) buf_free(&t->calls[i].arguments);
    buf_free(&t->provisional);
    memset(t, 0, sizeof *t);
    t->fd = -1;
}

static int turn_connect(Chat* chat, TurnState* t, Buf* request) {
    t->request = *request;
    t->fd = native_connect(chat);
    if (t->fd < 0) {
        fprintf(stderr, "moirai-chat: cannot reach the gateway at %s: %s\n",
                chat->socket_path, strerror(errno));
        t->fd = -1; /* request stays owned by t; turn_free releases it */
        return -1;
    }
    int flags = fcntl(t->fd, F_GETFL, 0);
    if (flags < 0 || fcntl(t->fd, F_SETFL, flags | O_NONBLOCK)) {
        int error = errno;
        close(t->fd);
        t->fd = -1;
        fprintf(stderr, "moirai-chat: cannot reach the gateway at %s: %s\n",
                chat->socket_path, strerror(error));
        return -1;
    }
    chatframe_init(&t->frame, t->fd, MAX_FRAME_BYTES);
    if (chatframe_request(&t->frame, (const unsigned char*)t->request.p,
                          t->request.n) != CF_DONE) {
        int error = errno;
        close(t->fd);
        t->fd = -1;
        fprintf(stderr, "moirai-chat: cannot reach the gateway at %s: %s\n",
                chat->socket_path, strerror(error));
        return -1;
    }
    t->phase = TURN_WRITE;
    return 0;
}

static int turn_begin(Chat* chat, const char* text, TurnState* t) {
    memset(t, 0, sizeof *t);
    t->fd = -1;
    if (choose_model(chat)) return -1;
    Buf input = {0};
    buf_puts(&input, "{\"role\":\"user\",\"content\":");
    json_put_str(&input, text);
    buf_putc(&input, '}');
    Buf request = {0};
    if (t->round == chat->tool_rounds)
        printf("(stopped after %d rounds of tool calls; say go on to continue)\n",
               chat->tool_rounds);
    buf_puts(&request, "{\"v\":1,\"op\":\"turn\",\"model\":");
    json_put_str(&request, chat->model);
    buf_puts(&request, ",\"conversation\":");
    json_put_string(&request, chat->session[0] ? chat->session : "new",
                    strlen(chat->session[0] ? chat->session : "new"));
    buf_puts(&request, ",\"stream_tools_text\":true");
    if (chat->effort) {
        buf_puts(&request, ",\"effort\":");
        json_put_str(&request, chat->effort);
    }
    if (chat->no_thinking) buf_puts(&request, ",\"thinking\":false");
    buf_puts(&request, ",\"input\":");
    buf_put(&request, input.p, input.n);
    if (client_tools_on(chat)) {
        buf_puts(&request, ",\"tools\":");
        native_tool_definitions(&request, chat);
    }
    buf_putc(&request, '}');
    buf_free(&input);
    t->first_round = 1;
    printf("model> ");
    fflush(stdout);
    return turn_connect(chat, t, &request);
}

static int turn_next_round(Chat* chat, TurnState* t, Buf next) {
    for (size_t i = 0; i < t->n_calls; i++) buf_free(&t->calls[i].arguments);
    t->n_calls = 0;
    t->round++;
    t->first_round = 0;
    if (t->round == chat->tool_rounds)
        printf("(stopped after %d rounds of tool calls; say go on to continue)\n",
               chat->tool_rounds);
    printf("model> ");
    fflush(stdout);
    return turn_connect(chat, t, &next);
}

static void commit_provisional(Chat* chat, TurnState* t) {
    if (t->provisional.n) {
        print_piece(chat, &t->channel, CHAT_TEXT,
                    (Str){t->provisional.p, t->provisional.n});
        web_emit(&chat->web, "text", t->provisional.p);
        t->provisional.n = 0;
        fflush(stdout);
    }
    t->provisional_saved = 0;
}

static void retract_provisional(Chat* chat, TurnState* t) {
    if (t->provisional_saved && isatty(STDOUT_FILENO)) {
        fputs("\0338\033[J", stdout);
        if (t->provisional_previous == CHAT_REASONING && chat->color)
            fputs("\033[90m", stdout);
        t->channel = t->provisional_previous;
        fflush(stdout);
    }
    t->provisional.n = 0;
    t->provisional_saved = 0;
}

/* Handles one complete gateway frame. Returns 1 when the turn is done,
 * -1 when it ended in error, 0 to keep reading frames. */
static int handle_frame(Chat* chat, TurnState* t, JVal* frame) {
    const JVal* event = json_get(frame, "event");
    int replay = streq(event, "progress") && streq(json_get(frame, "kind"), "replay");
    int prefill = streq(event, "progress") && streq(json_get(frame, "kind"), "prefill");
    if (t->replay_line && !replay && !prefill) {
        putchar('\n');
        if (streq(event, "reasoning") || streq(event, "text")) fputs("model> ", stdout);
        fflush(stdout);
        t->replay_line = 0;
    }
    if (streq(event, "started")) {
        const JVal* id = json_get(frame, "conversation");
        if (id && id->type == J_STR) {
            snprintf(chat->session, sizeof chat->session, "%.*s", (int)id->len, id->str);
            chat->session_active = 1;
            if (remember_workspace(chat))
                fprintf(stderr, "moirai-chat: workspace preference was not saved: %s\n", strerror(errno));
        }
    } else if (streq(event, "reasoning") || streq(event, "text")) {
        int thinking = streq(event, "reasoning");
        const JVal* piece = json_get(frame, "text");
        if ((!thinking || !chat->hide_reasoning) && piece && piece->type == J_STR) {
            if (!thinking && client_tools_on(chat)) {
                if (isatty(STDOUT_FILENO)) {
                    if (!t->provisional_saved) {
                        t->provisional_previous = t->channel;
                        fputs("\0337", stdout);
                        t->provisional_saved = 1;
                    }
                    print_piece(chat, &t->channel, CHAT_TEXT, (Str){piece->str, piece->len});
                    fflush(stdout);
                    web_emit(&chat->web, "text", piece->str);
                } else {
                    buf_put(&t->provisional, piece->str, piece->len);
                }
            } else {
                print_piece(chat, &t->channel, thinking ? CHAT_REASONING : CHAT_TEXT,
                            (Str){piece->str, piece->len});
                fflush(stdout);
                web_emit(&chat->web, event->str, piece->str);
            }
        }
    } else if (streq(event, "retract") && streq(json_get(frame, "channel"), "text")) {
        retract_provisional(chat, t);
    } else if (streq(event, "warning")) {
        const JVal* message = json_get(frame, "message");
        printf("\n[Memory warning: %s]\n", message && message->type == J_STR ? message->str : "");
    } else if (streq(event, "progress")) {
        if (replay || prefill) {
            const JVal* current = json_get(frame, "current");
            const JVal* total = json_get(frame, "total");
            if (current && current->type == J_NUM &&
                total && total->type == J_NUM && total->num > 0 &&
                current->num >= 0 && current->num <= total->num) {
                int tty = isatty(STDOUT_FILENO);
                int digits = total->num >= 10000 ? 3 : 1;
                unsigned scale = digits == 3 ? 1000 : 10;
                unsigned percent = (unsigned)(current->num * (100 * scale) / total->num);
                printf("%s[%s %.0f/%.0f tokens (%u.%0*u%%)]%s",
                       t->replay_line ? "\r" : "\n", replay ? "replaying" : "prefilling",
                       current->num, total->num,
                       percent / scale, digits, percent % scale, tty ? "" : "\n");
                t->replay_line = tty;
                fflush(stdout);
            }
            json_free(frame);
            return 0;
        }
        const char* phase = json_str(json_get(frame, "phase"));
        const JVal* part = json_get(frame, "part");
        const JVal* parts = json_get(frame, "parts");
        int number = part && part->type == J_NUM ? (int)part->num : 1;
        if (phase && (strcmp(t->progress_phase, phase) || t->progress_part != number)) {
            snprintf(t->progress_phase, sizeof t->progress_phase, "%s", phase);
            t->progress_part = number;
            if (!strcmp(phase, "summarizing")) {
                const JVal* mode = json_get(frame, "mode");
                int count = parts && parts->type == J_NUM ? (int)parts->num : 1;
                if (streq(mode, "runs") && count > 1)
                    printf("\n[compacting: summarizing the older messages, part %d of %d]\n",
                           number, count);
                else
                    printf("\n[compacting: the model is summarizing the conversation]\n");
            } else if (!strcmp(phase, "starting")) {
                printf("\n[compacting: starting a new session]\n");
            } else if (!strcmp(phase, "reading")) {
                printf("\n[compacting: the new session reads the summary]\n");
            } else if (!strcmp(phase, "done")) {
                const JVal* seconds = json_get(frame, "seconds");
                printf("\n[compacting: done in %.0f s]\n",
                       seconds && seconds->type == J_NUM ? seconds->num : 0.0);
            } else if (!strcmp(phase, "failed")) {
                printf("\n[compacting: failed]\n");
            }
            fflush(stdout);
        }
    } else if (streq(event, "tool_call")) {
        commit_provisional(chat, t);
        if (t->n_calls >= sizeof t->calls / sizeof t->calls[0]) {
            if (t->channel == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
            json_free(frame);
            if (t->fd >= 0) close(t->fd);
            t->fd = -1;
            fprintf(stderr, "moirai-chat: too many tool calls\n");
            return -1;
        }
        ToolCall* call = &t->calls[t->n_calls++];
        memset(call, 0, sizeof *call);
        const JVal* id = json_get(frame, "id");
        const JVal* name = json_get(frame, "name");
        const JVal* arguments = json_get(frame, "arguments");
        if (id && id->type == J_STR)
            snprintf(call->id, sizeof call->id, "%s", id->str);
        if (name && name->type == J_STR)
            snprintf(call->name, sizeof call->name, "%s", name->str);
        json_put_value(&call->arguments, arguments);
    } else if (streq(event, "end")) {
        if (!t->n_calls) commit_provisional(chat, t);
        if (t->channel == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
        t->channel = CHAT_EMPTY;
        json_free(frame);
        if (t->fd >= 0) close(t->fd);
        t->fd = -1;
        putchar('\n');
        if (!t->n_calls) return 1;
        if (t->round == chat->tool_rounds) return 1;
        if (!client_tools_on(chat)) {
            fprintf(stderr, "moirai-chat: %s\n",
                    chat->workspace[0]
                        ? "client tools are not available for this model"
                        : "no workspace is configured for client tools");
            return -1;
        }
        Buf next = {0};
        tool_request(chat, &next, t->calls, t->n_calls,
                     t->round + 1 == chat->tool_rounds);
        return turn_next_round(chat, t, next) ? -1 : 0;
    } else if (streq(event, "error")) {
        retract_provisional(chat, t);
        if (t->channel == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
        gateway_error(frame);
        json_free(frame);
        if (t->fd >= 0) close(t->fd);
        t->fd = -1;
        putchar('\n');
        return -1;
    }
    json_free(frame);
    return 0;
}

/* Advances the turn one step. Returns 1 when done, -1 on error, 0 when the
 * gateway fd needs polling before the next step. */
static int turn_step(Chat* chat, TurnState* t) {
    if (t->phase == TURN_WRITE) {
        cf_status status = chatframe_write_step(&t->frame);
        if (status == CF_DONE) {
            t->phase = TURN_READ;
            return 0;
        }
        if (status == CF_AGAIN) return 0;
        fprintf(stderr, "moirai-chat: cannot reach the gateway at %s: %s\n",
                chat->socket_path, strerror(errno));
        return -1;
    }
    cf_status status = chatframe_read_step(&t->frame);
    if (status == CF_AGAIN) return 0;
    if (status == CF_FAILED) {
        if (t->channel == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
        fprintf(stderr, "\nmoirai-chat: the gateway closed the connection\n");
        return -1;
    }
    size_t length;
    const unsigned char* body = chatframe_body(&t->frame, &length);
    JVal* frame = body ? json_parse((const char*)body, length) : NULL;
    chatframe_reset(&t->frame);
    if (!frame) {
        if (t->channel == CHAT_REASONING && chat->color) fputs("\033[0m", stdout);
        fprintf(stderr, "\nmoirai-chat: the gateway closed the connection\n");
        return -1;
    }
    return handle_frame(chat, t, frame);
}

/* Drives a started turn to completion, servicing the web server between
 * steps. Returns 0 on success, 1 on error. */
static int turn_drive(Chat* chat, TurnState* t) {
    for (;;) {
        int step = turn_step(chat, t);
        if (step > 0) return 0;
        if (step < 0) return 1;
        struct pollfd fds[2 + WEB_MAX_CLIENTS];
        fds[0].fd = t->fd;
        fds[0].events = t->phase == TURN_WRITE ? POLLOUT : POLLIN;
        fds[0].revents = 0;
        size_t web_count = web_collect(&chat->web, fds + 1, WEB_MAX_CLIENTS + 1);
        int ready = poll(fds, 1 + web_count, web_running(&chat->web) ? 1000 : -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            return 1;
        }
        web_handle(&chat->web, fds, 1, web_count);
        if (t->fd < 0) return 1; /* unreachable: steps that close the fd return first */
    }
}

/* Web UI callbacks: state comes from the local Chat only; history is a
 * unary gateway call, made only while no turn is in flight (web.c checks
 * the busy callback first). */
static void web_state_callback(void* ctx, Buf* out) {
    Chat* chat = ctx;
    buf_puts(out, "{\"model\":");
    json_put_str(out, chat->model ? chat->model : "");
    buf_puts(out, ",\"session\":");
    json_put_str(out, chat->session);
    buf_puts(out, ",\"workspace\":");
    json_put_str(out, chat->workspace);
    buf_puts(out, ",\"read_only\":");
    buf_puts(out, chat->read_only ? "true" : "false");
    buf_puts(out, ",\"busy\":");
    buf_puts(out, chat->turn_active ? "true" : "false");
    buf_printf(out, ",\"web_port\":%d}", web_running(&chat->web) ? chat->web.port : 0);
}

static int web_history_callback(void* ctx, Buf* out) {
    Chat* chat = ctx;
    if (!chat->session[0]) {
        buf_puts(out, "{\"error\":\"no conversation yet\"}");
        return 404;
    }
    JVal* reply = get_history(chat);
    if (!reply) return 502;
    buf_puts(out, "{\"session\":");
    json_put_str(out, chat->session);
    const JVal* messages = json_get(reply, "messages");
    buf_puts(out, ",\"messages\":[");
    for (size_t i = 0; i < messages->count; i++) {
        const JVal* message = messages->items[i];
        SavedMessage shown = saved_message(message);
        if (i) buf_putc(out, ',');
        if (!shown.thinking) {
            json_put_value(out, message);
            continue;
        }
        Buf text = {0}, reasoning = {0};
        while (shown.at < shown.end) {
            Buf* channel = shown.thinking ? &reasoning : &text;
            Str piece = saved_piece(&shown, chat);
            if (piece.n) buf_put_str(channel, piece);
        }
        buf_puts(out, "{\"role\":\"assistant\",\"content\":");
        json_put_string(out, text.p ? text.p : "", text.n);
        if (reasoning.n) {
            buf_puts(out, ",\"reasoning\":");
            json_put_string(out, reasoning.p, reasoning.n);
        }
        buf_putc(out, '}');
        buf_free(&text);
        buf_free(&reasoning);
    }
    buf_puts(out, "]}");
    json_free(reply);
    return 200;
}

static int web_busy_callback(void* ctx) {
    return ((Chat*)ctx)->turn_active;
}

static int web_command(Chat* chat, char* line) {
    char* argument = line + 4;
    while (*argument == ' ') argument++;
    if (!*argument) argument = "28888"; /* default port */
    if (!strcmp(argument, "off")) {
        if (!web_running(&chat->web)) {
            printf("! web UI is not running\n");
            return 0;
        }
        web_stop(&chat->web);
        puts("web UI stopped");
        return 0;
    }
    int port = 0;
    for (const char* p = argument; *p; p++) {
        if (!isdigit((unsigned char)*p) || port > 65535) {
            printf("! /web takes a port number (1-65535) or off\n");
            return 0;
        }
        port = port * 10 + (*p - '0');
    }
    if (port < 1 || port > 65535) {
        printf("! /web takes a port number (1-65535) or off\n");
        return 0;
    }
    if (web_running(&chat->web)) {
        printf("! web UI is already running at http://127.0.0.1:%d/ (run /web off first)\n",
               chat->web.port);
        return 0;
    }
    if (web_start(&chat->web, port, chat, web_state_callback,
                  web_history_callback, web_busy_callback)) {
        fprintf(stderr, "moirai-chat: cannot start web UI on 127.0.0.1:%d: %s\n",
                port, strerror(errno));
        return -1;
    }
    printf("web UI: http://127.0.0.1:%d/\n", port);
    printf("OTP: %s (expires in %d minutes, single use)\n",
           chat->web.otp, WEB_OTP_TTL_SECONDS / 60);
    return 0;
}

static int command(Chat* chat, char* line) {
    if (!strncmp(line, "/resume ", 8)) {
        if (chat->session[0] && release(chat, 1)) return -1;
        if (resolve_session(chat, line + 8)) return -1;
        if (restore_workspace(chat)) return -1;
        return show_history(chat, 10);
    }
    if (!strcmp(line, "/list") || !strncmp(line, "/list ", 6)) {
        return print_conversations(chat, !strcmp(line, "/list") ? 50 : atoi(line + 6));
    }
    if (!strncmp(line, "/history", 8)) {
        return show_history(chat, line[8] == ' ' ? atoi(line + 9) : 10);
    }
    if (!strcmp(line, "/model")) {
        print_models(chat);
        return 0;
    }
    if (!strncmp(line, "/model ", 7)) {
        const char* model = line + 7;
        JVal* reply = list_models(chat);
        if (!reply) return -1;
        const JVal* models = json_get(reply, "models");
        int found = 0;
        for (size_t i = 0; models && i < models->count; i++) {
            const JVal* id = json_get(models->items[i], "id");
            if (id && id->type == J_STR && !strcmp(id->str, model)) {
                found = 1;
                free(chat->model);
                chat->model = str_dup_n(id->str, id->len);
                set_model_capabilities(chat, models->items[i]);
                break;
            }
        }
        if (!found) {
            printf("! the gateway has no model %s\n", model);
        } else {
            printf("model %s\n", chat->model);
            if (chat->workspace[0] && !chat->client_tools_supported)
                printf("workspace tools are unavailable for this model; requests will omit them\n");
        }
        json_free(reply);
        return 0;
    }
    if (!strncmp(line, "/title ", 7) || !strcmp(line, "/title"))
        return set_title(chat, line + 6 + (line[6] == ' ' ? 1 : 0));
    if (!strcmp(line, "/compact"))
        return compact(chat);
    if (!strcmp(line, "/fork"))
        return fork_conversation_command(chat);
    if (!strcmp(line, "/new")) {
        if (release(chat, 1)) return -1;
        chat->session[0] = 0;
        return 0;
    }
    if (!strcmp(line, "/help")) {
        fputs(HELP, stdout);
        return 0;
    }
    if (!strcmp(line, "/tools")) {
        if (!chat->workspace[0]) puts("no tools: start with --workspace DIR");
        else if (!chat->client_tools_known && choose_model(chat)) return -1;
        else if (!chat->client_tools_supported)
            printf("workspace %s; no tools: model %s does not support client-owned tools\n",
                   chat->workspace, chat->model);
        else printf("workspace %s; tools: read_file, search%s\\n", chat->workspace,
                    chat->read_only ? "" : ", edit_file, run_command");
        return 0;
    }
    if (!strncmp(line, "/web", 4) && (line[4] == '\0' || line[4] == ' '))
        return web_command(chat, line);
    if (!strcmp(line, "/quit")) return 1;
    printf("! unknown command %s (/help lists them)\n", line);
    return 0;
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    setvbuf(stdout, NULL, _IONBF, 0); /* the poll loop must show prompts and /web's URL/OTP at once */
    Chat chat = {.tool_rounds = DEFAULT_TOOL_ROUNDS};
    web_init(&chat.web);
    if (!getcwd(chat.start_directory, sizeof chat.start_directory)) {
        fprintf(stderr, "moirai-chat: cannot read the current directory: %s\n", strerror(errno));
        return 1;
    }
    int list = 0, last = 0, explicit_resume = 0;
    char explicit_home[PATH_MAX] = "";
    int explicit_socket = 0;
    char* resume = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--socket") && i + 1 < argc) {
            snprintf(chat.socket_path, sizeof chat.socket_path, "%s", argv[++i]);
            explicit_socket = 1;
        } else if (!strcmp(argv[i], "--home") && i + 1 < argc) {
            const char* home = argv[++i];
            if (home[0] != '/' || strlen(home) >= sizeof explicit_home) {
                fprintf(stderr, "moirai-chat: --home must be an absolute path\n");
                return 2;
            }
            snprintf(explicit_home, sizeof explicit_home, "%s", home);
        }
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) {
            i++;
            chat.model = str_dup_n(argv[i], strlen(argv[i]));
        }
        else if (!strcmp(argv[i], "--resume") && i + 1 < argc) {
            resume = argv[++i];
            explicit_resume = 1;
        } else if (!strcmp(argv[i], "--last")) last = 1;
        else if (!strcmp(argv[i], "--list")) list = 1;
        else if (!strcmp(argv[i], "--keep")) chat.keep = 1;
        else if (!strcmp(argv[i], "--hide-reasoning")) chat.hide_reasoning = 1;
        else if (!strcmp(argv[i], "--no-think")) chat.no_thinking = 1;
        else if (!strcmp(argv[i], "--no-events")) chat.no_events = 1;
        else if ((!strcmp(argv[i], "--tool-rounds") || !strcmp(argv[i], "--max-tool-rounds")) &&
                 i + 1 < argc) {
            char* end = NULL;
            long rounds = strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end || rounds < 1 || rounds > INT_MAX) {
                fprintf(stderr, "moirai-chat: --tool-rounds must be a positive integer\n");
                return 2;
            }
            chat.tool_rounds = (int)rounds;
        }
        else if (!strcmp(argv[i], "--workspace") && i + 1 < argc) {
            if (chat.workspace_disabled) return 2;
            if (!realpath(argv[++i], chat.workspace)) {
                fprintf(stderr, "moirai-chat: %s is not a directory\n", argv[i]);
                return 2;
            }
            struct stat metadata;
            if (stat(chat.workspace, &metadata) || !S_ISDIR(metadata.st_mode)) {
                fprintf(stderr, "moirai-chat: %s is not a directory\n", argv[i]);
                return 2;
            }
            chat.workspace_override = 1;
            if (chdir(chat.workspace)) {
                fprintf(stderr, "moirai-chat: cannot use %s: %s\n",
                        chat.workspace, strerror(errno));
                return 2;
            }
            chat.interactive = isatty(STDIN_FILENO);
        } else if (!strcmp(argv[i], "--no-workspace")) {
            if (chat.workspace_override) return 2;
            chat.workspace_override = 1;
            chat.workspace_disabled = 1;
        } else if (!strcmp(argv[i], "--read-only")) {
            chat.read_only = 1;
            chat.read_only_override = 1;
        }
        else if (!strcmp(argv[i], "--yes")) chat.approve_all = 1;
        else if (!strcmp(argv[i], "--approvals") && i + 1 < argc) {
            const char* value = argv[++i];
            if (!strcmp(value, "terminal")) chat.approvals = 0;
            else if (!strcmp(value, "gateway")) chat.approvals = 1;
            else if (!strcmp(value, "both")) chat.approvals = 2;
            else return 2;
        } else if (!strcmp(argv[i], "--suspend") && i + 1 < argc) {
            const char* value = argv[++i];
            if (!strcmp(value, "auto")) chat.suspend = 0;
            else if (!strcmp(value, "ask")) chat.suspend = 1;
            else if (!strcmp(value, "never")) chat.suspend = 2;
            else return 2;
        }
        else if (!strcmp(argv[i], "--effort") && i + 1 < argc) {
            i++;
            chat.effort = str_dup_n(argv[i], strlen(argv[i]));
        }
        else if (!strcmp(argv[i], "--help")) {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (last && explicit_resume) {
        usage(argv[0]);
        return 2;
    }
    if (client_state_root(explicit_home, chat.state_root)) {
        fprintf(stderr, "moirai-chat: cannot locate the private client state directory\n");
        return 2;
    }
    if (!explicit_socket) {
        const char* environment_socket = explicit_home[0] ? NULL : getenv("MOIRAI_SOCKET");
        char* path = default_socket_path(explicit_home);
        snprintf(chat.socket_path, sizeof chat.socket_path, "%s",
                 environment_socket && *environment_socket ? environment_socket : path);
        free(path);
    }
    chat.color = isatty(STDOUT_FILENO) && !getenv("NO_COLOR");
    if (list) return print_conversations(&chat, 50) ? 1 : 0;
    if (last) {
        JVal* reply = unary(&chat, "conversation.list", "\"limit\":1");
        if (!reply) return 1;
        const JVal* conversations = json_get(reply, "conversations");
        if (!conversations || !conversations->count) {
            fprintf(stderr, "moirai-chat: there is no conversation to go on with\n");
            json_free(reply);
            return 1;
        }
        const JVal* id = json_get(conversations->items[0], "id");
        snprintf(chat.session, sizeof chat.session, "%s", id->str);
        json_free(reply);
        if (restore_workspace(&chat)) return 1;
    } else if (resume) {
        if (resolve_session(&chat, resume)) return 1;
        if (restore_workspace(&chat)) return 1;
    }
    if (choose_model(&chat)) return 1;
    printf("gateway socket %s, model %s. /help lists the commands.\n",
           chat.socket_path, chat.model);
    if (chat.session[0]) {
        printf("conversation %s\n", chat.session);
        if (show_history(&chat, 10) || choose_model(&chat)) return 1;
    }
    if (chat.workspace[0] && !chat.client_tools_supported)
        puts("workspace tools are unavailable for this model; requests will omit them.");
    /* Poll loop: stdin lines and the web server share one thread. A turn
     * is driven by turn_drive(), which polls the gateway fd itself and
     * services the web server between frames; typed input during a turn
     * stays buffered by the tty until the turn ends, as before. */
    Buf pending = {0}; /* partial stdin line, split on '\n' */
    int result = 0;
    int prompt_shown = 0;
    int eof = 0;
    for (;;) {
        for (;;) {
            if (!pending.p) break;
            char* nl = memchr(pending.p, '\n', pending.n);
            if (!nl) break;
            size_t n = (size_t)(nl - pending.p);
            if (n && pending.p[n - 1] == '\r') n--;
            char* text = str_dup_n(pending.p, n);
            size_t consumed = (size_t)(nl + 1 - pending.p);
            memmove(pending.p, nl + 1, pending.n - consumed);
            pending.n -= consumed;
            pending.p[pending.n] = '\0';
            prompt_shown = 0;
            if (!*text) {
                free(text);
                continue;
            }
            if (text[0] == '/' && strncmp(text, "//", 2)) {
                int action = command(&chat, text);
                free(text);
                if (action > 0) goto done;
                if (action < 0) result = 1;
            } else {
                const char* message = strncmp(text, "//", 2) == 0 ? text + 1 : text;
                TurnState turn;
                chat.turn_active = 1;
                if (turn_begin(&chat, message, &turn)) result = 1;
                else if (turn_drive(&chat, &turn)) result = 1;
                chat.turn_active = 0;
                turn_free(&turn);
                free(text);
            }
        }
        if (eof) break;
        if (chat.deferred_input[0]) {
            buf_put(&pending, chat.deferred_input, strlen(chat.deferred_input));
            buf_putc(&pending, '\n');
            chat.deferred_input[0] = 0;
            continue;
        }
        if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO) && !prompt_shown) {
            fputs("you> ", stdout);
            fflush(stdout);
            prompt_shown = 1;
        }
        struct pollfd fds[2 + WEB_MAX_CLIENTS];
        fds[0].fd = STDIN_FILENO;
        fds[0].events = POLLIN;
        fds[0].revents = 0;
        size_t web_count = web_collect(&chat.web, fds + 1, WEB_MAX_CLIENTS + 1);
        int ready = poll(fds, 1 + web_count, web_running(&chat.web) ? 1000 : -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready > 0 && (fds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
            char block[4096];
            ssize_t got = read(STDIN_FILENO, block, sizeof block);
            if (got > 0) buf_put(&pending, block, (size_t)got);
            else if (got == 0) eof = 1;
            else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) eof = 1;
        }
        web_handle(&chat.web, fds, 1, web_count);
    }
done:
    buf_free(&pending);
    web_stop(&chat.web);
    if (release(&chat, 0)) result = 1;
    free(chat.model);
    free(chat.effort);
    return result;
}
