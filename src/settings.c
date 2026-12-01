#include "settings.h"
#include "suite_path.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define TRIM " \t\r\n"
#define DEFAULT_ROUNDS 4

static const char* const BUILTIN[] = {"clock", "timers", "reflection"};
enum { N_BUILTIN = 3 };

/* ---- the default system prompt ------------------------------------------ */

/* Whether the bytes are well-formed UTF-8, as python's strict decoder defines it. */
static int utf8_valid(const unsigned char* s, size_t n) {
    for (size_t i = 0; i < n;) {
        unsigned char c = s[i];
        size_t more;
        unsigned long cp;
        if (c < 0x80) { i++; continue; }
        if (c >= 0xC2 && c <= 0xDF) { more = 1; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { more = 2; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { more = 3; cp = c & 0x07; }
        else return 0;
        if (i + more >= n) return 0;
        for (size_t k = 1; k <= more; k++) {
            if ((s[i + k] & 0xC0) != 0x80) return 0;
            cp = (cp << 6) | (s[i + k] & 0x3F);
        }
        if ((more == 2 && cp < 0x800) || (more == 3 && cp < 0x10000) || cp > 0x10FFFF ||
            (cp >= 0xD800 && cp <= 0xDFFF))
            return 0;
        i += more + 1;
    }
    return 1;
}

char* settings_default_system(size_t* n) {
    const char* path = getenv("MOIRAI_DEFAULT_SYSTEM_FILE");
    if (n) *n = 0;
    if (!path || !*path) return NULL;
    FILE* file = fopen(path, "rb");
    if (!file) {
        if (errno != ENOENT)
            fprintf(stderr, "moirai: ignoring MOIRAI_DEFAULT_SYSTEM_FILE %s: %s\n", path, strerror(errno));
        return NULL;
    }
    unsigned char* data = malloc(SETTINGS_MAX_SYSTEM + 2);
    size_t size = fread(data, 1, SETTINGS_MAX_SYSTEM + 1, file);
    int failed = ferror(file);
    int saved = errno;
    fclose(file);
    const char* why = NULL;
    if (failed) why = strerror(saved);
    else if (size > SETTINGS_MAX_SYSTEM) why = "larger than 65536 bytes";
    else if (!utf8_valid(data, size)) why = "not valid UTF-8";
    if (why) {
        fprintf(stderr, "moirai: ignoring MOIRAI_DEFAULT_SYSTEM_FILE %s: %s\n", path, why);
        free(data);
        return NULL;
    }
    size_t start = 0;
    while (start < size && strchr(TRIM, data[start])) start++;
    while (size > start && strchr(TRIM, data[size - 1])) size--;
    if (size == start) {
        free(data);
        return NULL;
    }
    char* text = str_dup_n((const char*)data + start, size - start);
    if (n) *n = size - start;
    free(data);
    return text;
}

/* ---- the built-in MCP servers ------------------------------------------- */

static const char* const SERVER_TOOLS[N_BUILTIN][3] = {
    {"clock", NULL, NULL}, {"timer", "alarm", NULL}, {"reflection_scratchpad", NULL, NULL}};
static const char* const QUALIFIED[N_BUILTIN][3] = {
    {"clock/clock", NULL, NULL},
    {"timers/timer", "timers/alarm", NULL},
    {"reflection/reflection_scratchpad", NULL, NULL}};

static int builtin_index(const char* name) {
    for (int i = 0; i < N_BUILTIN; i++)
        if (!strcmp(name, BUILTIN[i])) return i;
    return -1;
}

static void comma(Buf* out, int* first) {
    if (!*first) buf_putc(out, ',');
    *first = 0;
}

static int in_list(const char* const* list, const char* s) {
    for (; *list; list++)
        if (!strcmp(*list, s)) return 1;
    return 0;
}

/* The root of $MOIRAI_PATH, else .moirai under $MYTH_OF_ER_HOME, else "~/.moirai" expanded; NULL with err set when
 * MOIRAI_PATH is not absolute. */
char* settings_moirai_root(char* err, size_t errlen) {
    const char* set = getenv("MOIRAI_PATH");
    if (set && *set) {
        if (set[0] != '/') {
            snprintf(err, errlen, "MOIRAI_PATH must be an absolute path, not '%s'", set);
            return NULL;
        }
        char* root = strdup(set);
        size_t n = strlen(root);
        while (n > 1 && root[n - 1] == '/') root[--n] = '\0';
        return root;
    }
    const char* suite = suite_home();
    const char* home = suite ? suite : getenv("HOME");
    Buf root = {0};
    buf_puts(&root, home ? home : "");
    buf_puts(&root, "/.moirai");
    return root.p;
}

static void put_server(Buf* out, int index, const char* root) {
    buf_puts(out, "{\"allowed_tools\":[");
    for (int i = 0; SERVER_TOOLS[index][i]; i++) {
        if (i) buf_putc(out, ',');
        json_put_string(out, SERVER_TOOLS[index][i], strlen(SERVER_TOOLS[index][i]));
    }
    buf_puts(out, "],\"args\":[");
    if (index == 2) {
        Buf state = {0};
        buf_printf(&state, "%s/reflection/scratchpad.json", root);
        buf_puts(out, "\"--state-file\",");
        json_put_string(out, state.p, state.n);
        buf_free(&state);
    }
    Buf command = {0};
    buf_printf(&command, "%s/bin/moirai-%s", root, BUILTIN[index]);
    buf_puts(out, "],\"command\":");
    json_put_string(out, command.p, command.n);
    buf_free(&command);
    buf_puts(out, ",\"env\":{},\"timeout\":20}");
}

static int orchestrates(const JVal* catalog, const JVal* model) {
    const char* template = json_str(json_get(model, "chat_template"));
    const char* style = template ? json_str(json_get(json_get(catalog, template), "style")) : NULL;
    return style && (!strcmp(style, "granite_h") || !strcmp(style, "rwkv") || !strcmp(style, "qwen3_5"));
}

/* One model's object, with its mcp_orchestration adjusted. */
static void put_model(Buf* out, const JVal* catalog, const JVal* model, const int enabled[], int* offered) {
    const JVal* orchestration = json_get(model, "mcp_orchestration");
    int has = orchestration && orchestration->type == J_OBJ;
    int any_chosen = 0;
    for (int i = 0; i < N_BUILTIN; i++) any_chosen |= enabled[i];
    if (!has && !(any_chosen && orchestrates(catalog, model))) {
        json_put_value(out, model);
        return;
    }
    /* the tools after: the model's own, minus those of servers now off, plus the chosen ones */
    Buf tools = {0};
    const char* kept[64];
    size_t nkept = 0;
    int first_tool = 1;
    const JVal* before = has ? json_get(orchestration, "tools") : NULL;
    for (size_t i = 0; before && before->type == J_ARR && i < before->count; i++) {
        const char* name = json_str(before->items[i]);
        int gone = 0;
        for (int s = 0; name && s < N_BUILTIN; s++)
            if (!enabled[s] && in_list(QUALIFIED[s], name)) gone = 1;
        if (gone) continue;
        comma(&tools, &first_tool);
        json_put_value(&tools, before->items[i]);
        if (name && nkept < 64) kept[nkept++] = name;
    }
    for (int s = 0; s < N_BUILTIN; s++) {
        for (int i = 0; enabled[s] && QUALIFIED[s][i]; i++) {
            int present = 0;
            for (size_t k = 0; k < nkept; k++) present |= !strcmp(kept[k], QUALIFIED[s][i]);
            if (present) continue;
            comma(&tools, &first_tool);
            json_put_string(&tools, QUALIFIED[s][i], strlen(QUALIFIED[s][i]));
        }
    }
    Buf block = {0};
    if (!first_tool) {
        buf_putc(&block, '{');
        int first = 1;
        for (size_t i = 0; has && i < orchestration->count; i++) {
            if (!strcmp(orchestration->keys[i], "tools")) continue;
            comma(&block, &first);
            json_put_string(&block, orchestration->keys[i], strlen(orchestration->keys[i]));
            buf_putc(&block, ':');
            json_put_value(&block, orchestration->items[i]);
        }
        if (!has) {
            comma(&block, &first);
            buf_printf(&block, "\"max_rounds\":%d", DEFAULT_ROUNDS);
        }
        comma(&block, &first);
        buf_puts(&block, "\"tools\":[");
        buf_put(&block, tools.p, tools.n);
        buf_puts(&block, "]}");
        *offered = 1;
    }
    buf_putc(out, '{');
    int first = 1, wrote = 0;
    for (size_t i = 0; i < model->count; i++) {
        if (!strcmp(model->keys[i], "mcp_orchestration")) {
            if (block.n) {
                comma(out, &first);
                buf_puts(out, "\"mcp_orchestration\":");
                buf_put(out, block.p, block.n);
            }
            wrote = 1;
            continue;
        }
        comma(out, &first);
        json_put_string(out, model->keys[i], strlen(model->keys[i]));
        buf_putc(out, ':');
        json_put_value(out, model->items[i]);
    }
    if (!wrote && block.n) {
        comma(out, &first);
        buf_puts(out, "\"mcp_orchestration\":");
        buf_put(out, block.p, block.n);
    }
    buf_putc(out, '}');
    buf_free(&tools);
    buf_free(&block);
}

int settings_apply_builtin_mcp(const JVal* catalog, const char* text, size_t n, Buf* out, char* err, size_t errlen) {
    const char* list = getenv("MOIRAI_BUILTIN_MCP");
    if (!list) return 0;
    int enabled[N_BUILTIN] = {0};
    for (const char* p = list; *p;) {
        const char* end = strchr(p, ',');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        while (len && strchr(TRIM, *p)) { p++; len--; }
        while (len && strchr(TRIM, p[len - 1])) len--;
        if (len) {
            char name[32];
            int index = -1;
            if (len < sizeof name) {
                memcpy(name, p, len);
                name[len] = '\0';
                index = builtin_index(name);
            }
            if (index < 0) {
                snprintf(err, errlen, "MOIRAI_BUILTIN_MCP names unknown built-in servers: %.*s (known: clock, "
                                      "timers, reflection)", (int)len, p);
                return -1;
            }
            enabled[index] = 1;
        }
        p = end ? end + 1 : p + strlen(p);
    }
    JVal* root = json_parse(text, n);
    const JVal* models = json_get(root, "models");
    const JVal* servers = json_get(root, "mcp_servers");
    if (!root || root->type != J_OBJ || !models || models->type != J_OBJ || (servers && servers->type != J_OBJ)) {
        json_free(root);
        return 0;
    }
    char* moirai = settings_moirai_root(err, errlen);
    if (!moirai) {
        json_free(root);
        return -1;
    }
    for (int i = 0; i < N_BUILTIN; i++) {
        if (!enabled[i]) continue;
        Buf program = {0};
        buf_printf(&program, "%s/bin/moirai-%s", moirai, BUILTIN[i]);
        struct stat info;
        if (stat(program.p, &info) != 0 || !S_ISREG(info.st_mode) || access(program.p, X_OK) != 0) {
            snprintf(err, errlen, "built-in MCP server %s is not installed: %s is missing (make build/moirai-%s, "
                                  "then make install)", BUILTIN[i], program.p, BUILTIN[i]);
            buf_free(&program);
            free(moirai);
            json_free(root);
            return -1;
        }
        buf_free(&program);
    }

    const JVal* wakeups = json_get(root, "wakeups");
    const char* wakeup_server = wakeups && wakeups->type == J_OBJ && json_get(wakeups, "server")
                                    ? json_str(json_get(wakeups, "server")) : "timers";
    int drop_wakeups = !enabled[1] && wakeups && wakeups->type == J_OBJ && wakeup_server &&
                       !strcmp(wakeup_server, "timers");

    int first = 1, wrote_servers = 0, offered = 0;
    buf_putc(out, '{');
    for (size_t i = 0; i < root->count; i++) {
        const char* key = root->keys[i];
        if (!strcmp(key, "wakeups") && drop_wakeups) continue;
        comma(out, &first);
        json_put_string(out, key, strlen(key));
        buf_putc(out, ':');
        if (!strcmp(key, "mcp_servers")) {
            wrote_servers = 1;
            buf_putc(out, '{');
            int inner = 1;
            for (size_t k = 0; k < servers->count; k++) {
                if (builtin_index(servers->keys[k]) >= 0) continue;
                comma(out, &inner);
                json_put_string(out, servers->keys[k], strlen(servers->keys[k]));
                buf_putc(out, ':');
                json_put_value(out, servers->items[k]);
            }
            for (int s = 0; s < N_BUILTIN; s++) {
                if (!enabled[s]) continue;
                comma(out, &inner);
                json_put_string(out, BUILTIN[s], strlen(BUILTIN[s]));
                buf_putc(out, ':');
                put_server(out, s, moirai);
            }
            buf_putc(out, '}');
        } else if (!strcmp(key, "models")) {
            buf_putc(out, '{');
            int inner = 1;
            for (size_t k = 0; k < models->count; k++) {
                comma(out, &inner);
                json_put_string(out, models->keys[k], strlen(models->keys[k]));
                buf_putc(out, ':');
                if (models->items[k]->type == J_OBJ) put_model(out, catalog, models->items[k], enabled, &offered);
                else json_put_value(out, models->items[k]);
            }
            buf_putc(out, '}');
        } else {
            json_put_value(out, root->items[i]);
        }
    }
    if (!wrote_servers) {
        comma(out, &first);
        buf_puts(out, "\"mcp_servers\":{");
        int inner = 1;
        for (int s = 0; s < N_BUILTIN; s++) {
            if (!enabled[s]) continue;
            comma(out, &inner);
            json_put_string(out, BUILTIN[s], strlen(BUILTIN[s]));
            buf_putc(out, ':');
            put_server(out, s, moirai);
        }
        buf_putc(out, '}');
    }
    if (enabled[1] && !wakeups && offered) {    /* timers need the gateway's wake-up scheduler */
        comma(out, &first);
        buf_puts(out, "\"wakeups\":{\"max_per_day\":20,\"server\":\"timers\"}");
    }
    buf_putc(out, '}');
    free(moirai);
    json_free(root);
    return 1;
}
