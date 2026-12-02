#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <signal.h>
#include <unistd.h>

#include "buf.h"
#include "json.h"

#define MAX_FRAME_BYTES (32u << 20)
#define SESSION_ID_LEN 16

typedef struct {
    char socket_path[sizeof(((struct sockaddr_un*)0)->sun_path)];
    char* model;
    char session[SESSION_ID_LEN + 1];
    int keep;
    int hide_reasoning;
    int no_thinking;
    int no_events;
    char* effort;
} Chat;

static const char HELP[] =
    "Commands:\n"
    "  /list [N]         the newest conversations\n"
    "  /new              release this conversation and start another\n"
    "  /resume ID        go on with a conversation (a prefix will do)\n"
    "  /history [N]      the last N messages (default 10)\n"
    "  /model [ID]       show models, or switch the conversation\n"
    "  /title TEXT       set its title (empty text clears it)\n"
    "  /help             this text\n"
    "  /quit             release the conversation and leave\n"
    "  //TEXT            send a message beginning with /\n";

static void usage(const char* program) {
    fprintf(stderr,
            "usage: %s [--socket PATH] [--model ID] [--resume ID | --last] [--list]\n"
            "          [--keep] [--effort low|medium|xhigh] [--no-think]\n"
            "          [--hide-reasoning] [--no-events]\n", program);
}

static int streq(const JVal* value, const char* wanted) {
    return value && value->type == J_STR && !strcmp(value->str, wanted);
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

static int read_exact(int fd, char* data, size_t n) {
    while (n) {
        ssize_t got = read(fd, data, n);
        if (got < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (!got) return -1;
        data += got;
        n -= (size_t)got;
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
    if (!n || n > MAX_FRAME_BYTES) return -1;
    uint32_t length = htonl((uint32_t)n);
    return write_all(fd, (const char*)&length, sizeof length) ||
           write_all(fd, request, n) ? -1 : 0;
}

static JVal* native_frame(int fd) {
    uint32_t network_length;
    if (read_exact(fd, (char*)&network_length, sizeof network_length)) return NULL;
    uint32_t length = ntohl(network_length);
    if (!length || length > MAX_FRAME_BYTES) return NULL;
    char* body = malloc(length + 1);
    if (!body || read_exact(fd, body, length)) {
        free(body);
        return NULL;
    }
    body[length] = 0;
    JVal* frame = json_parse(body, length);
    free(body);
    return frame;
}

static JVal* native_unary(const Chat* chat, const char* request) {
    int fd = native_connect(chat);
    if (fd < 0) return NULL;
    JVal* reply = NULL;
    if (!native_send(fd, request, strlen(request))) reply = native_frame(fd);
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
    json_put_string(&request, op, strlen(op));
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

static char* default_socket_path(void) {
    const char* root = getenv("MOIRAI_PATH");
    const char* suite = getenv("MYTH_OF_ER_HOME");
    const char* home = getenv("HOME");
    Buf path = {0};
    if (root && *root) buf_printf(&path, "%s/run/moirai.sock", root);
    else if (suite && *suite) buf_printf(&path, "%s/.moirai/run/moirai.sock", suite);
    else buf_printf(&path, "%s/.moirai/run/moirai.sock", home && *home ? home : ".");
    char* value = str_dup_n(path.p, path.n);
    buf_free(&path);
    return value;
}

static JVal* list_models(Chat* chat) {
    return unary(chat, "models", NULL);
}

static int choose_model(Chat* chat) {
    if (chat->model) return 0;
    JVal* reply = list_models(chat);
    if (!reply) return -1;
    const JVal* model = json_get(reply, "default");
    if (!model || model->type != J_STR || !model->len) {
        const JVal* models = json_get(reply, "models");
        if (models && models->count) model = json_get(models->items[0], "id");
    }
    if (!model || model->type != J_STR) {
        fprintf(stderr, "moirai-chat: the gateway serves no model\n");
        json_free(reply);
        return -1;
    }
    chat->model = str_dup_n(model->str, model->len);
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

static void print_message(const JVal* message) {
    const JVal* role = json_get(message, "role");
    const JVal* content = json_get(message, "content");
    const char* who = role && role->type == J_STR && !strcmp(role->str, "assistant") ? "model" :
                      role && role->type == J_STR && !strcmp(role->str, "user") ? "you" : role->str;
    printf("%s> ", who);
    if (content && content->type == J_STR) printf("%s", content->str);
    putchar('\n');
}

static int show_history(Chat* chat, int count) {
    if (!chat->session[0]) {
        fprintf(stderr, "moirai-chat: send a message first\n");
        return -1;
    }
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_string(&extra, chat->session, strlen(chat->session));
    JVal* reply = unary(chat, "conversation.get", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    const JVal* messages = json_get(reply, "messages");
    size_t start = messages && count > 0 && messages->count > (size_t)count ?
        messages->count - (size_t)count : 0;
    for (size_t i = start; messages && i < messages->count; i++)
        print_message(messages->items[i]);
    const JVal* model = json_get(reply, "model");
    if (model && model->type == J_STR && (!chat->model || strcmp(chat->model, model->str))) {
        free(chat->model);
        chat->model = str_dup_n(model->str, model->len);
    }
    json_free(reply);
    return 0;
}

static int release(Chat* chat, int force) {
    if (!chat->session[0] || (!force && chat->keep)) return 0;
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_string(&extra, chat->session, strlen(chat->session));
    JVal* reply = unary(chat, "conversation.release", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    json_free(reply);
    chat->session[0] = 0;
    return 0;
}

static int set_title(Chat* chat, const char* title) {
    if (!chat->session[0]) {
        fprintf(stderr, "moirai-chat: send a message first\n");
        return -1;
    }
    Buf extra = {0};
    buf_puts(&extra, "\"id\":");
    json_put_string(&extra, chat->session, strlen(chat->session));
    buf_puts(&extra, ",\"title\":");
    json_put_string(&extra, title, strlen(title));
    JVal* reply = unary(chat, "conversation.title", extra.p);
    buf_free(&extra);
    if (!reply) return -1;
    json_free(reply);
    puts("title set");
    return 0;
}

static int send_turn(Chat* chat, const char* text) {
    if (choose_model(chat)) return -1;
    const char* session = chat->session[0] ? chat->session : "new";
    Buf request = {0};
    buf_puts(&request, "{\"v\":1,\"op\":\"turn\",\"model\":");
    json_put_string(&request, chat->model, strlen(chat->model));
    buf_puts(&request, ",\"conversation\":");
    json_put_string(&request, session, strlen(session));
    if (chat->effort) {
        buf_puts(&request, ",\"effort\":");
        json_put_string(&request, chat->effort, strlen(chat->effort));
    }
    if (chat->no_thinking) buf_puts(&request, ",\"thinking\":false");
    buf_puts(&request, ",\"input\":{\"role\":\"user\",\"content\":");
    json_put_string(&request, text, strlen(text));
    buf_puts(&request, "}}");
    int fd = native_connect(chat);
    if (fd < 0 || native_send(fd, request.p, request.n)) {
        fprintf(stderr, "moirai-chat: cannot reach the gateway at %s: %s\n",
                chat->socket_path, strerror(errno));
        if (fd >= 0) close(fd);
        buf_free(&request);
        return -1;
    }
    buf_free(&request);
    int reasoning = 0;
    printf("model> ");
    fflush(stdout);
    while (1) {
        JVal* frame = native_frame(fd);
        if (!frame) {
            close(fd);
            fprintf(stderr, "\nmoirai-chat: the gateway closed the connection\n");
            return -1;
        }
        const JVal* event = json_get(frame, "event");
        if (streq(event, "started")) {
            const JVal* id = json_get(frame, "conversation");
            if (id && id->type == J_STR)
                snprintf(chat->session, sizeof chat->session, "%.*s", (int)id->len, id->str);
        } else if (streq(event, "reasoning")) {
            reasoning = 1;
            const JVal* piece = json_get(frame, "text");
            if (!chat->hide_reasoning && piece && piece->type == J_STR) {
                fwrite(piece->str, 1, piece->len, stdout);
                fflush(stdout);
            }
        } else if (streq(event, "text")) {
            const JVal* piece = json_get(frame, "text");
            if (piece && piece->type == J_STR) {
                if (reasoning) {
                    if (!chat->hide_reasoning) fputs("</think>\n\n", stdout);
                    reasoning = 0;
                }
                fwrite(piece->str, 1, piece->len, stdout);
                fflush(stdout);
            }
        } else if (streq(event, "warning")) {
            const JVal* message = json_get(frame, "message");
            printf("\n[Memory warning: %s]\n", message && message->type == J_STR ? message->str : "");
        } else if (streq(event, "tool_call")) {
            fprintf(stderr, "moirai-chat: the model requested a client tool; "
                    "workspace tools are not yet available in the C chat client\n");
            json_free(frame);
            close(fd);
            return -1;
        } else if (streq(event, "end")) {
            json_free(frame);
            close(fd);
            putchar('\n');
            return 0;
        } else if (streq(event, "error")) {
            gateway_error(frame);
            json_free(frame);
            close(fd);
            putchar('\n');
            return -1;
        }
        json_free(frame);
    }
}

static int command(Chat* chat, char* line) {
    if (!strncmp(line, "/resume ", 8)) {
        if (chat->session[0] && release(chat, 1)) return -1;
        return resolve_session(chat, line + 8) ? -1 : show_history(chat, 10);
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
            if (id && id->type == J_STR && !strcmp(id->str, model)) found = 1;
        }
        if (!found) {
            printf("! the gateway has no model %s\n", model);
        } else {
            free(chat->model);
            chat->model = str_dup_n(model, strlen(model));
            printf("model %s\n", chat->model);
        }
        json_free(reply);
        return 0;
    }
    if (!strncmp(line, "/title ", 7) || !strcmp(line, "/title"))
        return set_title(chat, line + 6 + (line[6] == ' ' ? 1 : 0));
    if (!strcmp(line, "/new")) {
        if (release(chat, 1)) return -1;
        chat->session[0] = 0;
        return 0;
    }
    if (!strcmp(line, "/help")) {
        fputs(HELP, stdout);
        return 0;
    }
    if (!strcmp(line, "/quit")) return 1;
    printf("! unknown command %s (/help lists them)\n", line);
    return 0;
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    Chat chat = {0};
    int list = 0, last = 0, explicit_resume = 0;
    char* resume = NULL;
    char* path = default_socket_path();
    const char* environment_socket = getenv("MOIRAI_SOCKET");
    snprintf(chat.socket_path, sizeof chat.socket_path, "%s",
             environment_socket && *environment_socket ? environment_socket : path);
    free(path);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--socket") && i + 1 < argc)
            snprintf(chat.socket_path, sizeof chat.socket_path, "%s", argv[++i]);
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
    } else if (resume) {
        if (resolve_session(&chat, resume)) return 1;
    }
    if (choose_model(&chat)) return 1;
    printf("gateway socket %s, model %s. /help lists the commands.\n",
           chat.socket_path, chat.model);
    if (chat.session[0]) {
        printf("conversation %s\n", chat.session);
        show_history(&chat, 10);
    }
    char* line = NULL;
    size_t cap = 0;
    int result = 0;
    while (!feof(stdin)) {
        if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) {
            fputs("you> ", stdout);
            fflush(stdout);
        }
        ssize_t n = getline(&line, &cap, stdin);
        if (n < 0) break;
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (!n) continue;
        if (line[0] == '/' && strncmp(line, "//", 2)) {
            int action = command(&chat, line);
            if (action > 0) break;
            if (action < 0) result = 1;
        } else {
            const char* text = strncmp(line, "//", 2) == 0 ? line + 1 : line;
            if (send_turn(&chat, text)) result = 1;
        }
    }
    free(line);
    if (release(&chat, 0)) result = 1;
    free(chat.model);
    free(chat.effort);
    return result;
}
