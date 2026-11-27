#include "mcp.h"
#include "proc.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "schema.h"

#define MAX_LINE (1024 * 1024)

extern char** environ;

/* ---- configuration ---------------------------------------------------- */

static char* dup_expanded(const char* path) {
    if (path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char* home = getenv("HOME");
        if (home && *home) {
            size_t home_n = strlen(home), rest_n = strlen(path + 1);
            char* result = malloc(home_n + rest_n + 1);
            if (result) {
                memcpy(result, home, home_n);
                memcpy(result + home_n, path + 1, rest_n + 1);
            }
            return result;
        }
    }
    return strdup(path);
}

static int set_err(char* err, size_t errlen, const char* fmt, ...)
    __attribute__((format(printf, 3, 4)));

static int set_err(char* err, size_t errlen, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return -1;
}

static int is_executable_file(const char* path) {
    struct stat info;
    return stat(path, &info) == 0 && S_ISREG(info.st_mode) && access(path, X_OK) == 0;
}

static int on_path(const char* command) {
    const char* path = getenv("PATH");
    if (!path) return 0;
    char* copy = strdup(path);
    int found = 0;
    for (char* dir = strtok(copy, ":"); dir && !found; dir = strtok(NULL, ":")) {
        char candidate[4096];
        snprintf(candidate, sizeof candidate, "%s/%s", dir, command);
        found = is_executable_file(candidate);
    }
    free(copy);
    return found;
}

static int load_server(const char* name, const JVal* config, McpServer* out,
                       char* err, size_t errlen) {
    if (config->type != J_OBJ) return set_err(err, errlen, "MCP server must be an object");
    static const char* const known[] = {"command", "args", "cwd", "env", "allowed_tools",
                                        "timeout"};
    for (size_t i = 0; i < config->count; i++) {
        int ok = 0;
        for (size_t k = 0; k < sizeof known / sizeof *known; k++)
            if (!strcmp(config->keys[i], known[k])) ok = 1;
        if (!ok) return set_err(err, errlen, "unknown MCP server configuration field");
    }
    const char* command = json_str(json_get(config, "command"));
    if (!command || !*command)
        return set_err(err, errlen, "MCP server command must be a non-empty string");
    const JVal* args = json_get(config, "args");
    if (args && args->type != J_ARR)
        return set_err(err, errlen, "MCP server args must be an array of strings");
    const JVal* env = json_get(config, "env");
    if (env && env->type != J_OBJ)
        return set_err(err, errlen, "MCP server env must contain string values");
    const JVal* cwd = json_get(config, "cwd");
    if (cwd && (cwd->type != J_STR || !cwd->len))
        return set_err(err, errlen, "MCP server cwd must be a non-empty string");
    const JVal* allowed = json_get(config, "allowed_tools");
    if (allowed && allowed->type != J_ARR)
        return set_err(err, errlen, "allowed_tools must be an array of distinct tool names");
    const JVal* timeout = json_get(config, "timeout");
    double seconds = 30;
    if (timeout) {
        if (timeout->type != J_NUM || !(timeout->num > 0) || timeout->num > 1e9)
            return set_err(err, errlen, "MCP server timeout must be a positive number");
        seconds = timeout->num;
    }

    memset(out, 0, sizeof *out);
    out->name = strdup(name);
    out->command = dup_expanded(command);
    out->timeout = seconds;
    if (cwd) out->cwd = dup_expanded(cwd->str);
    if (args) {
        out->args = calloc(args->count ? args->count : 1, sizeof *out->args);
        for (size_t i = 0; i < args->count; i++) {
            if (args->items[i]->type != J_STR)
                return set_err(err, errlen, "MCP server args must be an array of strings");
            out->args[out->nargs++] = strdup(args->items[i]->str);
        }
    }
    if (env) {
        out->env_keys = calloc(env->count ? env->count : 1, sizeof *out->env_keys);
        out->env_values = calloc(env->count ? env->count : 1, sizeof *out->env_values);
        for (size_t i = 0; i < env->count; i++) {
            if (env->items[i]->type != J_STR)
                return set_err(err, errlen, "MCP server env must contain string values");
            out->env_keys[out->nenv] = strdup(env->keys[i]);
            out->env_values[out->nenv++] = strdup(env->items[i]->str);
        }
    }
    if (allowed) {
        out->allowed = calloc(allowed->count ? allowed->count : 1, sizeof *out->allowed);
        for (size_t i = 0; i < allowed->count; i++) {
            const JVal* tool = allowed->items[i];
            if (tool->type != J_STR || !tool->len)
                return set_err(err, errlen,
                               "allowed_tools must be an array of distinct tool names");
            for (size_t j = 0; j < out->nallowed; j++)
                if (!strcmp(out->allowed[j], tool->str))
                    return set_err(err, errlen,
                                   "allowed_tools must be an array of distinct tool names");
            out->allowed[out->nallowed++] = strdup(tool->str);
        }
    }
    if (out->cwd) {
        struct stat info;
        if (stat(out->cwd, &info) != 0 || !S_ISDIR(info.st_mode))
            return set_err(err, errlen, "MCP server %s cwd is not an existing directory", name);
    }
    int found = strchr(out->command, '/') ? is_executable_file(out->command)
                                          : on_path(out->command);
    if (!found)
        return set_err(err, errlen, "MCP server %s executable is missing or not executable",
                       name);
    return 0;
}

static void free_server(McpServer* s) {
    free(s->name);
    free(s->command);
    free(s->cwd);
    for (size_t i = 0; i < s->nargs; i++) free(s->args[i]);
    for (size_t i = 0; i < s->nenv; i++) { free(s->env_keys[i]); free(s->env_values[i]); }
    for (size_t i = 0; i < s->nallowed; i++) free(s->allowed[i]);
    free(s->args); free(s->env_keys); free(s->env_values); free(s->allowed);
}

void mcp_registry_free(McpRegistry* registry) {
    for (size_t i = 0; i < registry->count; i++) free_server(&registry->servers[i]);
    free(registry->servers);
    registry->servers = NULL;
    registry->count = 0;
}

int mcp_registry_load(const JVal* config, McpRegistry* registry, char* err, size_t errlen) {
    memset(registry, 0, sizeof *registry);
    const JVal* servers = config ? json_get(config, "mcp_servers") : NULL;
    if (!servers) return 0;
    if (servers->type != J_OBJ) return set_err(err, errlen, "mcp_servers must be an object");
    registry->servers = calloc(servers->count ? servers->count : 1, sizeof *registry->servers);
    for (size_t i = 0; i < servers->count; i++) {
        const char* name = servers->keys[i];
        if (!*name || strchr(name, '/')) {
            mcp_registry_free(registry);
            return set_err(err, errlen,
                           "MCP server names must be non-empty and cannot contain '/'");
        }
        McpServer server;
        if (load_server(name, servers->items[i], &server, err, errlen) != 0) {
            free_server(&server);
            mcp_registry_free(registry);
            return -1;
        }
        registry->servers[registry->count++] = server;
    }
    return 0;
}

const McpServer* mcp_registry_get(const McpRegistry* registry, const char* name) {
    for (size_t i = 0; i < registry->count; i++)
        if (!strcmp(registry->servers[i].name, name)) return &registry->servers[i];
    return NULL;
}

int mcp_tool_allowed(const McpServer* server, const char* tool) {
    for (size_t i = 0; i < server->nallowed; i++)
        if (!strcmp(server->allowed[i], tool)) return 1;
    return 0;
}

/* ---- stdio JSON-RPC client -------------------------------------------- */

typedef struct {
    pid_t pid;
    int in_fd, out_fd;
    Buf rx;
    long next_id;
    double deadline;
    char* err;
    size_t errlen;
} Client;

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static int remaining_ms(const Client* c) {
    double left = c->deadline - now_seconds();
    if (left <= 0) return 0;
    return left > 3600 ? 3600000 : (int)(left * 1000) + 1;
}

static int timed_out(Client* c, const char* what) {
    return set_err(c->err, c->errlen,
                   "MCP operation timed out%s; a tool call may have executed",
                   what ? what : "");
}

static const char* const DEFAULT_ENVIRONMENT[] = {"HOME", "LOGNAME", "PATH", "SHELL", "TERM",
                                                  "USER"};

/* "KEY=VALUE" for a child's environment. */
static char* env_entry(const char* key, const char* value) {
    size_t key_n = strlen(key), value_n = strlen(value);
    char* entry = malloc(key_n + value_n + 2);
    memcpy(entry, key, key_n);
    entry[key_n] = '=';
    memcpy(entry + key_n + 1, value, value_n + 1);
    return entry;
}

/* The server runs in its own process group with a whitelisted environment and stderr discarded. */
static int spawn_server(const McpServer* s, Client* c) {
    int to_child[2], from_child[2];
    if (pipe(to_child) || pipe(from_child)) return set_err(c->err, c->errlen, "pipe failed");
    const size_t defaults = sizeof DEFAULT_ENVIRONMENT / sizeof *DEFAULT_ENVIRONMENT;
    char** envp = calloc(defaults + s->nenv + 1, sizeof *envp);
    size_t env_n = 0;
    for (size_t i = 0; i < defaults; i++) {
        const char* name = DEFAULT_ENVIRONMENT[i];
        const char* value = getenv(name);
        int overridden = 0;
        for (size_t k = 0; k < s->nenv; k++)
            if (!strcmp(s->env_keys[k], name)) overridden = 1;
        if (value && !overridden) envp[env_n++] = env_entry(name, value);
    }
    for (size_t k = 0; k < s->nenv; k++) envp[env_n++] = env_entry(s->env_keys[k], s->env_values[k]);
    char** argv = calloc(s->nargs + 2, sizeof *argv);
    argv[0] = s->command;
    for (size_t i = 0; i < s->nargs; i++) argv[i + 1] = s->args[i];

    int null = open("/dev/null", O_WRONLY);
    ProcOptions options = {to_child[0], from_child[1], null >= 0 ? null : PROC_INHERIT, s->cwd, envp, 1};
    pid_t pid = 0;
    int rc = proc_spawn(argv, &options, &pid);
    if (null >= 0) close(null);
    for (size_t i = 0; i < env_n; i++) free(envp[i]);
    free(envp);
    free(argv);
    close(to_child[0]);
    close(from_child[1]);
    if (rc) {
        close(to_child[1]);
        close(from_child[0]);
        return set_err(c->err, c->errlen, "cannot start the MCP server: %s", strerror(rc));
    }
    c->pid = pid;
    c->in_fd = to_child[1];
    c->out_fd = from_child[0];
    fcntl(c->in_fd, F_SETFL, fcntl(c->in_fd, F_GETFL) | O_NONBLOCK);
    fcntl(c->out_fd, F_SETFL, fcntl(c->out_fd, F_GETFL) | O_NONBLOCK);
    fcntl(c->in_fd, F_SETFD, FD_CLOEXEC);
    fcntl(c->out_fd, F_SETFD, FD_CLOEXEC);
    return 0;
}

static int wait_for_exit(pid_t pid, int milliseconds) {
    double stop = now_seconds() + milliseconds / 1000.0;
    for (;;) {
        int status;
        pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid || (done < 0 && errno != EINTR)) return 1;
        if (now_seconds() >= stop) return 0;
        struct timespec pause = {0, 10 * 1000 * 1000};
        nanosleep(&pause, NULL);
    }
}

static void stop_server(Client* c) {
    if (c->pid <= 0) return;
    if (c->in_fd >= 0) close(c->in_fd);
    if (c->out_fd >= 0) close(c->out_fd);
    c->in_fd = c->out_fd = -1;
    if (!wait_for_exit(c->pid, 1500)) {
        kill(-c->pid, SIGTERM);
        if (!wait_for_exit(c->pid, 1500)) {
            kill(-c->pid, SIGKILL);
            wait_for_exit(c->pid, 3000);
        }
    } else {
        kill(-c->pid, SIGKILL); /* children the server left behind */
    }
    c->pid = 0;
}

static int write_line(Client* c, const char* data, size_t n) {
    Buf line = {0};
    buf_put(&line, data, n);
    buf_putc(&line, '\n');
    size_t sent = 0;
    while (sent < line.n) {
        ssize_t written = write(c->in_fd, line.p + sent, line.n - sent);
        if (written > 0) {
            sent += (size_t)written;
            continue;
        }
        if (written < 0 && errno == EINTR) continue;
        if (written < 0 && errno != EAGAIN) {
            buf_free(&line);
            return set_err(c->err, c->errlen, "MCP server closed its input");
        }
        struct pollfd pfd = {c->in_fd, POLLOUT, 0};
        int wait = remaining_ms(c);
        if (!wait || poll(&pfd, 1, wait) == 0) {
            buf_free(&line);
            return timed_out(c, "");
        }
    }
    buf_free(&line);
    return 0;
}

/* Reads one line into *line. Returns 0 on success, -1 with the error set. */
static int read_line(Client* c, Buf* line) {
    for (;;) {
        char* newline = c->rx.n ? memchr(c->rx.p, '\n', c->rx.n) : NULL;
        if (newline) {
            size_t length = (size_t)(newline - c->rx.p);
            buf_put(line, c->rx.p, length);
            memmove(c->rx.p, newline + 1, c->rx.n - length - 1);
            c->rx.n -= length + 1;
            c->rx.p[c->rx.n] = '\0';
            return 0;
        }
        if (c->rx.n > MAX_LINE)
            return set_err(c->err, c->errlen, "MCP server message exceeds the size limit");
        struct pollfd pfd = {c->out_fd, POLLIN, 0};
        int wait = remaining_ms(c);
        if (!wait) return timed_out(c, "");
        int ready = poll(&pfd, 1, wait);
        if (ready < 0 && errno == EINTR) continue;
        if (ready == 0) return timed_out(c, "");
        char chunk[8192];
        ssize_t got = read(c->out_fd, chunk, sizeof chunk);
        if (got > 0) {
            buf_put(&c->rx, chunk, (size_t)got);
        } else if (got == 0) {
            return set_err(c->err, c->errlen,
                           "MCP server exited or closed its output; a tool call may have "
                           "executed");
        } else if (errno != EAGAIN && errno != EINTR) {
            return set_err(c->err, c->errlen, "reading from the MCP server failed");
        }
    }
}

static int send_object(Client* c, const char* body, size_t length) {
    return write_line(c, body, length);
}

static void reply_to_server_request(Client* c, const JVal* message) {
    const JVal* id = json_get(message, "id");
    const char* method = json_str(json_get(message, "method"));
    Buf out = {0};
    buf_puts(&out, "{\"jsonrpc\":\"2.0\",\"id\":");
    json_put_value(&out, id);
    if (method && !strcmp(method, "ping")) {
        buf_puts(&out, ",\"result\":{}}");
    } else {
        buf_puts(&out, ",\"error\":{\"code\":-32601,\"message\":\"method not supported\"}}");
    }
    write_line(c, out.p, out.n);
    buf_free(&out);
}

/* Sends a request and waits for its response; *result is owned by the caller. */
static int rpc(Client* c, const char* method, size_t method_n, const char* params, size_t params_n,
               JVal** result) {
    long id = ++c->next_id;
    Buf request = {0};
    buf_printf(&request, "{\"jsonrpc\":\"2.0\",\"id\":%ld,\"method\":", id);
    json_put_string(&request, method, method_n);
    if (params) {
        buf_puts(&request, ",\"params\":");
        buf_put(&request, params, params_n);
    }
    buf_putc(&request, '}');
    int status = send_object(c, request.p, request.n);
    buf_free(&request);
    if (status != 0) return -1;
    for (;;) {
        Buf line = {0};
        if (read_line(c, &line) != 0) {
            buf_free(&line);
            return -1;
        }
        JVal* message = line.n ? json_parse(line.p, line.n) : NULL;
        buf_free(&line);
        if (!message || message->type != J_OBJ) {
            json_free(message);
            continue; /* servers may print banners or logs on stdout */
        }
        const JVal* message_id = json_get(message, "id");
        const JVal* message_method = json_get(message, "method");
        if (message_method && message_id) {
            reply_to_server_request(c, message);
            json_free(message);
            continue;
        }
        if (message_method || !message_id) {
            json_free(message);
            continue;
        }
        if (message_id->type != J_NUM || (long)message_id->num != id) {
            json_free(message);
            continue;
        }
        const JVal* error = json_get(message, "error");
        if (error) {
            const char* text = json_str(json_get(error, "message"));
            set_err(c->err, c->errlen, "MCP operation failed: %s",
                    text ? text : "server returned an error");
            json_free(message);
            return -1;
        }
        const JVal* body = json_get(message, "result");
        if (!body || body->type != J_OBJ) {
            json_free(message);
            return set_err(c->err, c->errlen, "MCP server returned an invalid result");
        }
        /* Detach the result from the envelope. */
        Buf copy = {0};
        json_put_value(&copy, body);
        json_free(message);
        *result = json_parse(copy.p, copy.n);
        buf_free(&copy);
        if (!*result) return set_err(c->err, c->errlen, "MCP server returned an invalid result");
        return 0;
    }
}

static int session_open(const McpServer* s, Client* c) {
    memset(&c->rx, 0, sizeof c->rx);
    c->in_fd = c->out_fd = -1;
    c->pid = 0;
    c->next_id = 0;
    c->deadline = now_seconds() + s->timeout;
    if (spawn_server(s, c) != 0) return -1;
    JVal* init = NULL;
    static const char params[] =
        "{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{},"
        "\"clientInfo\":{\"name\":\"moirai\",\"version\":\"1\"}}";
    if (rpc(c, LIT("initialize"), params, sizeof params - 1, &init) != 0) return -1;
    const char* version = json_str(json_get(init, "protocolVersion"));
    static const char* const supported[] = {"2024-11-05", "2025-03-26", "2025-06-18",
                                            "2025-11-25"};
    int known = 0;
    for (size_t i = 0; version && i < sizeof supported / sizeof *supported; i++)
        if (!strcmp(version, supported[i])) known = 1;
    json_free(init);
    if (!known)
        return set_err(c->err, c->errlen, "MCP server uses an unsupported protocol version");
    return send_object(c, LIT("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}"));
}

static void session_close(Client* c) {
    stop_server(c);
    buf_free(&c->rx);
}

/* ---- discovery -------------------------------------------------------- */

typedef struct {
    JVal* pages[MCP_MAX_PAGES];
    size_t npages;
    const JVal* tools[MCP_MAX_TOOLS];
    size_t count;
} Discovery;

static void discovery_free(Discovery* d) {
    for (size_t i = 0; i < d->npages; i++) json_free(d->pages[i]);
    d->npages = d->count = 0;
}

static int by_name(const void* a, const void* b) {
    return strcmp(json_str(json_get(*(const JVal* const*)a, "name")),
                  json_str(json_get(*(const JVal* const*)b, "name")));
}

static int discover(Client* c, Discovery* d) {
    char* cursors[MCP_MAX_PAGES] = {0};
    size_t ncursors = 0;
    int status = -1;
    const char* cursor = NULL;
    for (size_t page = 0; page < MCP_MAX_PAGES; page++) {
        Buf params = {0};
        buf_puts(&params, "{");
        if (cursor) {
            buf_puts(&params, "\"cursor\":");
            json_put_string(&params, cursor, strlen(cursor));
        }
        buf_puts(&params, "}");
        JVal* result = NULL;
        int rc = rpc(c, LIT("tools/list"), params.p, params.n, &result);
        buf_free(&params);
        if (rc != 0) goto done;
        d->pages[d->npages++] = result;
        const JVal* tools = json_get(result, "tools");
        if (!tools || tools->type != J_ARR) {
            set_err(c->err, c->errlen, "MCP server returned an invalid tool list");
            goto done;
        }
        for (size_t i = 0; i < tools->count; i++) {
            const char* name = json_str(json_get(tools->items[i], "name"));
            if (!name || !*name) {
                set_err(c->err, c->errlen, "MCP server returned a tool without a name");
                goto done;
            }
            for (size_t k = 0; k < d->count; k++)
                if (!strcmp(json_str(json_get(d->tools[k], "name")), name)) {
                    set_err(c->err, c->errlen, "server returned duplicate tool name: %s", name);
                    goto done;
                }
            if (d->count >= MCP_MAX_TOOLS) {
                set_err(c->err, c->errlen, "server returned too many tools");
                goto done;
            }
            d->tools[d->count++] = tools->items[i];
        }
        const char* next = json_str(json_get(result, "nextCursor"));
        if (!next) {
            status = 0;
            goto done;
        }
        for (size_t k = 0; k < ncursors; k++)
            if (!strcmp(cursors[k], next)) {
                set_err(c->err, c->errlen, "server returned a repeated pagination cursor");
                goto done;
            }
        cursors[ncursors++] = strdup(next);
        cursor = cursors[ncursors - 1];
    }
    set_err(c->err, c->errlen, "server returned too many tool pages");
done:
    for (size_t k = 0; k < ncursors; k++) free(cursors[k]);
    if (status == 0) qsort(d->tools, d->count, sizeof d->tools[0], by_name);
    return status;
}

/* Content blocks list "type" first, as the Python MCP client does. */
static void put_content(Buf* out, const JVal* content) {
    buf_putc(out, '[');
    for (size_t i = 0; i < content->count; i++) {
        const JVal* block = content->items[i];
        if (i) buf_putc(out, ',');
        if (block->type != J_OBJ || !json_get(block, "type")) {
            json_put_value(out, block);
            continue;
        }
        buf_puts(out, "{\"type\":");
        json_put_value(out, json_get(block, "type"));
        for (size_t k = 0; k < block->count; k++) {
            if (!strcmp(block->keys[k], "type")) continue;
            buf_putc(out, ',');
            json_put_string(out, block->keys[k], strlen(block->keys[k]));
            buf_putc(out, ':');
            json_put_value(out, block->items[k]);
        }
        buf_putc(out, '}');
    }
    buf_putc(out, ']');
}

static void put_tool(Buf* out, const JVal* tool, int allowed) {
    buf_putc(out, '{');
    for (size_t i = 0; i < tool->count; i++) {
        if (i) buf_putc(out, ',');
        json_put_string(out, tool->keys[i], strlen(tool->keys[i]));
        buf_putc(out, ':');
        json_put_value(out, tool->items[i]);
    }
    if (tool->count) buf_putc(out, ',');
    buf_puts(out, allowed ? "\"allowed\":true}" : "\"allowed\":false}");
}

int mcp_list_tools(const McpServer* server, Buf* out, char* err, size_t errlen) {
    if (errlen) err[0] = '\0';
    Client c = {0};
    c.err = err;
    c.errlen = errlen;
    Discovery d = {{0}, 0, {0}, 0};
    int status = -1;
    if (session_open(server, &c) != 0 || discover(&c, &d) != 0) goto done;
    Buf listing = {0};
    buf_puts(&listing, "{\"tools\":[");
    for (size_t i = 0; i < d.count; i++) {
        if (i) buf_putc(&listing, ',');
        put_tool(&listing, d.tools[i],
                 mcp_tool_allowed(server, json_str(json_get(d.tools[i], "name"))));
    }
    buf_puts(&listing, "]}");
    if (listing.n > MCP_MAX_BYTES) {
        set_err(err, errlen, "tool listing exceeds the size limit");
    } else {
        buf_put(out, listing.p, listing.n);
        status = 0;
    }
    buf_free(&listing);
done:
    discovery_free(&d);
    session_close(&c);
    return status;
}

/* The part of a tool result a model needs. Returns 0 with *out extended, or -1 with *err set. */
static int format_call_result(const JVal* result, Buf* out, char* err, size_t errlen) {
    const JVal* content = json_get(result, "content");
    if (json_get(result, "inputRequests") || json_get(result, "inputRequired"))
        return set_err(err, errlen, "tool requested additional input; it was not retried");
    if (!content || content->type != J_ARR)
        return set_err(err, errlen, "tool result is invalid or unsupported; the call may have executed");
    /* Only what a model needs, in a fixed order; protocol metadata is dropped. */
    Buf body = {0};
    buf_puts(&body, "{\"result\":{\"content\":");
    put_content(&body, content);
    const JVal* structured = json_get(result, "structuredContent");
    if (structured && structured->type != J_NULL) {
        buf_puts(&body, ",\"structuredContent\":");
        json_put_value(&body, structured);
    }
    const JVal* flag = json_get(result, "isError");
    buf_puts(&body, flag && flag->type == J_BOOL && flag->boolean ? ",\"isError\":true"
                                                                 : ",\"isError\":false");
    buf_puts(&body, "}}");
    int status = 0;
    if (body.n > MCP_MAX_BYTES) {
        status = set_err(err, errlen, "tool result exceeds the size limit");
    } else {
        buf_put(out, body.p, body.n);
    }
    buf_free(&body);
    return status;
}

int mcp_call_tool(const McpServer* server, const char* tool, const char* arguments_json,
                  Buf* out, char* err, size_t errlen) {
    if (errlen) err[0] = '\0';
    if (!mcp_tool_allowed(server, tool))
        return set_err(err, errlen, "tool is not in this server's allowed_tools");
    const size_t arguments_n = strlen(arguments_json);
    if (arguments_n > MCP_MAX_BYTES)
        return set_err(err, errlen, "arguments exceed the size limit");
    JVal* arguments = json_parse(arguments_json, arguments_n);
    if (!arguments || arguments->type != J_OBJ) {
        json_free(arguments);
        return set_err(err, errlen, "tool arguments must be an object");
    }

    Client c = {0};
    c.err = err;
    c.errlen = errlen;
    Discovery d = {{0}, 0, {0}, 0};
    JVal* result = NULL;
    int status = -1;
    if (session_open(server, &c) != 0 || discover(&c, &d) != 0) goto done;

    const JVal* advertised = NULL;
    for (size_t i = 0; i < d.count; i++)
        if (!strcmp(json_str(json_get(d.tools[i], "name")), tool)) advertised = d.tools[i];
    if (!advertised) {
        set_err(err, errlen, "configured tool was not advertised by the server");
        goto done;
    }
    const JVal* schema = json_get(advertised, "inputSchema");
    JVal* default_schema = NULL;
    if (!schema) {
        default_schema = json_parse(LIT("{\"type\":\"object\"}"));
        schema = default_schema;
    }
    char detail[256];
    int valid = schema_validate(schema, arguments, detail, sizeof detail);
    json_free(default_schema);
    if (valid != 0) {
        set_err(err, errlen, "tool arguments or schema are invalid: %s", detail);
        goto done;
    }

    Buf params = {0};
    buf_puts(&params, "{\"name\":");
    json_put_string(&params, tool, strlen(tool));
    buf_puts(&params, ",\"arguments\":");
    json_put_value(&params, arguments);
    buf_putc(&params, '}');
    int rc = rpc(&c, LIT("tools/call"), params.p, params.n, &result);
    buf_free(&params);
    if (rc != 0) {
        size_t used = strlen(err);
        if (!strstr(err, "may have executed") && used + 40 < errlen)
            snprintf(err + used, errlen - used, "; a tool call may have executed");
        goto done;
    }
    status = format_call_result(result, out, err, errlen);
done:
    json_free(result);
    discovery_free(&d);
    session_close(&c);
    json_free(arguments);
    return status;
}
