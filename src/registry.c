#include "registry.h"
#include "suite_path.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "buf.h"
#include "json.h"

enum { FP16 = 1, Q8_0 = 2, Q4_K_M = 4, Q4_K = 8 };
#define ALL (FP16 | Q8_0 | Q4_K_M)

typedef struct {
    const char* template_id;
    const char* tools_dir;
    const char* create;
    const char* input;
    const char* output;
    const char* shutdown;
    const char* backend_dir;
    const char* backend;
    const char* weights;
    const char* kernels;
    int precisions;
    int single_precision;
    int external; /* RWKV: weights and tokenizer live outside bin/ */
    const char* weights_dir;
    const char* asset_model;
    unsigned compaction_context;
} ModelSpec;

/* Programs named <prefix>_session_create, <prefix>_input_frontend, ... */
#define FAMILY(template_id, dir, prefix, backend_dir, backend, weights, kernels, precisions, \
               single) \
    {template_id, dir, prefix "_session_create", prefix "_input_frontend", \
     prefix "_output_frontend", prefix "_shutdown", backend_dir, backend, weights, kernels, \
     precisions, single, 0, NULL, NULL, 0}

static const ModelSpec MODELS[] = {
    FAMILY("qwen2.5-32b", "qwen2.5", "qwen", "qwen2.5/32b", "qwen_backend",
           "qwen_weights_aot.bin", "qwen_kernels.metallib", ALL, 0),
    FAMILY("qwen2.5-72b", "qwen2.5/72b", "qwen72", "qwen2.5/72b", "qwen72_backend",
           "qwen_weights_aot.bin", "granite_kernels.metallib", Q8_0 | Q4_K_M, 0),
    FAMILY("deepseek-r1-distill-qwen-32b", "deepseek-r1-distill-qwen-32b", "deepseek",
           "deepseek-r1-distill-qwen-32b", "deepseek_backend", "qwen_weights_aot.bin",
           "deepseek_kernels.metallib", ALL, 0),
    FAMILY("deepseek-r1-distill-llama-70b", "deepseek-r1-distill-llama-70b", "r1_llama",
           "deepseek-r1-distill-llama-70b", "r1_llama_backend", "qwen_weights_aot.bin",
           "granite_kernels.metallib", Q8_0 | Q4_K_M, 0),
    /* 123B: only Q4_K_M fits in memory. */
    FAMILY("devstral-2-123b-instruct-2512", "devstral-2-123b-instruct-2512", "devstral",
           "devstral-2-123b-instruct-2512", "devstral_backend", "qwen_weights_aot.bin",
           "granite_kernels.metallib", Q4_K_M, 0),
    FAMILY("qwen3.8-27b", "qwen3.8-27b", "qwen3_5", "qwen3.8-27b", "qwen3_5_backend",
           "qwen3_5_weights_aot.bin", "qwen3_5_kernels.metallib", ALL, 0),
    {"qwen3.8-27b-512k", "qwen3.8-27b-512k", "qwen3_5_session_create",
     "qwen3_5_input_frontend", "qwen3_5_output_frontend", "qwen3_5_shutdown",
     "qwen3.8-27b-512k", "qwen3_5_backend", "qwen3_5_weights_aot.bin",
     "qwen3_5_kernels.metallib", Q4_K_M, 0, 0, "qwen3.8-27b",
     "qwen3.8-27b", 524288},
    {"qwen3.8-27b-512k-kivi8-g128", "qwen3.8-27b-512k-kivi8-g128", "qwen3_5_session_create",
     "qwen3_5_input_frontend", "qwen3_5_output_frontend", "qwen3_5_shutdown",
     "qwen3.8-27b-512k-kivi8-g128", "qwen3_5_backend", "qwen3_5_weights_aot.bin",
     "qwen3_5_kernels.metallib", Q4_K_M, 0, 0, "qwen3.8-27b",
     "qwen3.8-27b", 524288},
    FAMILY("qwen3.5-27b", "qwen3.5-27b", "qwen3_5", "qwen3.5-27b", "qwen3_5_backend",
           "qwen3_5_weights_aot.bin", "qwen3_5_kernels.metallib", ALL, 0),
    {"muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b", "muse_session_create",
     "muse_input_frontend", "muse_output_frontend", "muse_shutdown",
     "muse-glimmer-1.5-30b", "muse_glimmer_backend", "muse_glimmer_weights_aot.bin",
     "muse_glimmer_kernels.metallib", Q4_K, 0, 0, NULL, NULL, 1048576},
    {"muse-glimmer-1.5-30b-kivi8-g128", "muse-glimmer-1.5-30b-kivi8-g128", "muse_session_create",
     "muse_input_frontend", "muse_output_frontend", "muse_shutdown",
     "muse-glimmer-1.5-30b-kivi8-g128", "muse_glimmer_backend", "muse_glimmer_weights_aot.bin",
     "muse_glimmer_kernels.metallib", Q4_K, 0, 0, "muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b", 1048576},
    /* INT8 activations on the INT4 weights, for comparison with Meta's engine: faster prompts, further from
     * the reference than the two profiles above. */
    {"muse-glimmer-1.5-30b-w4a8", "muse-glimmer-1.5-30b-w4a8", "muse_session_create",
     "muse_input_frontend", "muse_output_frontend", "muse_shutdown",
     "muse-glimmer-1.5-30b-w4a8", "muse_glimmer_backend", "muse_glimmer_weights_aot.bin",
     "muse_glimmer_kernels.metallib", Q4_K, 0, 0, "muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b", 1048576},
    FAMILY("deepseek-v2-lite-chat", "deepseek-v2-lite-chat", "deepseek_v2",
           "deepseek-v2-lite-chat", "deepseek_v2_backend", "deepseek_v2_weights_aot.bin",
           "deepseek_v2_kernels.metallib", ALL, 0),
    FAMILY("kanana-2-30b-a3b-instruct", "kanana-2-30b-a3b", "kanana", "kanana-2-30b-a3b",
           "kanana_backend", "kanana_weights_aot.bin", "kanana_kernels.metallib", ALL, 0),
    FAMILY("granite-4.0-h-small", "granite-4.0-h-small", "granite_h", "granite-4.0-h-small",
           "granite_h_backend", "granite_h_weights_aot.bin", "granite_h_kernels.metallib", ALL,
           0),
    FAMILY("granite-4.2-8b", "granite-4.2/8b", "granite", "granite-4.2/8b", "granite_backend",
           "qwen_weights_aot.bin", "granite_kernels.metallib", ALL, 0),
    {"granite-4.2-8b-transmla", "granite-4.2/8b-transmla",
     "granite_session_create", "granite_input_frontend",
     "granite_output_frontend", "granite_shutdown",
     "granite-4.2/8b-transmla", "granite_backend",
     "qwen_weights_aot.bin", "granite_kernels.metallib",
     FP16, 0, 0, "granite-4.2/8b-transmla", "granite-4.2-8b", 0},
    FAMILY("granite-4.2-30b", "granite-4.2/30b", "granite", "granite-4.2/30b",
           "granite_backend", "qwen_weights_aot.bin", "granite_kernels.metallib", ALL, 0),
    {"granite-4.2-30b-512k", "granite-4.2/30b-512k", "granite_session_create",
     "granite_input_frontend", "granite_output_frontend", "granite_shutdown",
     "granite-4.2/30b-512k", "granite_backend", "qwen_weights_aot.bin",
     "granite_kernels.metallib", Q4_K_M, 0, 0, "granite-4.2/30b",
     "granite-4.2-30b", 524288},
    {"granite-4.2-30b-512k-kivi8-g128", "granite-4.2/30b-512k-kivi8-g128",
     "granite_session_create", "granite_input_frontend", "granite_output_frontend",
     "granite_shutdown", "granite-4.2/30b-512k-kivi8-g128", "granite_backend",
     "qwen_weights_aot.bin", "granite_kernels.metallib", Q4_K_M, 0, 0,
     "granite-4.2/30b", "granite-4.2-30b", 524288},
    FAMILY("mamba-codestral-7b", "mamba-codestral-7b", "codestral", "mamba-codestral-7b",
           "codestral_backend", "granite_h_weights_aot.bin", "granite_h_kernels.metallib", ALL,
           0),
    FAMILY("zamba2-7b-instruct", "zamba2-7b-instruct", "zamba2", "zamba2-7b-instruct",
           "zamba2_backend", "granite_h_weights_aot.bin", "granite_h_kernels.metallib", ALL,
           0),
    FAMILY("jamba-v0.1", "jamba-v0.1", "jamba", "jamba-v0.1", "jamba_backend",
           "granite_h_weights_aot.bin", "granite_h_kernels.metallib", Q8_0 | Q4_K_M, 0),
    FAMILY("bitnet-b1.58-2b-4t", "bitnet-b1.58-2b-4t", "bitnet", "bitnet-b1.58-2b-4t",
           "bitnet_backend", "bitnet_weights_aot.bin", "bitnet_kernels.metallib", FP16, 1),
    FAMILY("falcon3-10b-instruct-1.58bit", "falcon3-10b-instruct-1.58bit", "falcon3",
           "falcon3-10b-instruct-1.58bit", "falcon3_backend", "bitnet_weights_aot.bin",
           "falcon3_kernels.metallib", FP16, 1),
    FAMILY("gemma-4-31b", "gemma-4-31b", "gemma4", "gemma-4-31b",
           "gemma4_backend", "gemma_weights_aot.bin", "gemma4_kernels.metallib",
           Q8_0 | Q4_K_M, 0),
    {"rwkv7-1.5b-20260805", "rwkv7", "rwkv7_session_create", "rwkv7_input", "rwkv7_output",
     "rwkv7_shutdown", "rwkv7", "rwkv7_backend", "weights/rwkv7-1.5b-20260805-fp16.aot",
     "rwkv7_state.metallib", FP16, 1, 1, NULL, NULL, 0},
};

#define RWKV_TOKENIZER "models/rwkv7-1.5b-20260805/tokenizer.aot"

/* Smaller precisions first, so the first installed model is a sensible default. */
static const struct { int bit; const char* name; } ORDER[] = {
    {Q4_K, "q4_k"}, {Q4_K_M, "q4_k_m"}, {Q8_0, "q8_0"}, {FP16, "fp16"},
};

typedef struct {
    char id[128];
    const char* label;
    const char* precision;
    const ModelSpec* spec;
    int installed;
    char missing[8][128];
    int nmissing;
    size_t id_n;
} Entry;

static char* expand(const char* path) { return suite_expand(path); }

/* The number of characters snprintf stored, given what it returned. */
static size_t stored(int written, size_t size) {
    return written < 0 ? 0 : (size_t)written < size ? (size_t)written : size - 1;
}

static int executable(const char* path) {
    char* real = expand(path);
    struct stat info;
    int ok = stat(real, &info) == 0 && S_ISREG(info.st_mode) && access(real, X_OK) == 0;
    free(real);
    return ok;
}

static int regular(const char* path) {
    char* real = expand(path);
    struct stat info;
    int ok = stat(real, &info) == 0 && S_ISREG(info.st_mode);
    free(real);
    return ok;
}

static size_t join(char* out, size_t size, const char* a, const char* b, const char* c,
                   const char* d) {
    return stored(snprintf(out, size, "%s%s%s%s%s%s%s", a, b ? "/" : "", b ? b : "", c ? "/" : "",
                           c ? c : "", d ? "/" : "", d ? d : ""),
                  size);
}

/* Each path helper writes the path to out and returns its length. */
static size_t tool_path(char* out, size_t size, const char* prefix, const ModelSpec* s,
                        const char* name) {
    char bin[1024];
    snprintf(bin, sizeof bin, "%s/bin", prefix);
    return join(out, size, bin, s->tools_dir, name, NULL);
}

/* Where a session tool or frontend is. A Qwen3.5/3.8 precision has its own, built with its context limit beside its
 * backend (`make qwen3_5_all` in moirae); an install from before that has one set for every precision, which is used
 * while the precision has none (_tool in moirai/model_registry.py). */
static size_t precision_tool_path(char* out, size_t size, const char* prefix, const ModelSpec* s,
                                  const char* precision, const char* name) {
    size_t shared = tool_path(out, size, prefix, s, name);
    if (strncmp(s->template_id, "muse-", 5) != 0 &&
        strncmp(s->template_id, "qwen3.", 6) != 0 &&
        strncmp(s->template_id, "granite-4.2-", 12) != 0) return shared;
    char own[1536];
    char bin[1024];
    snprintf(bin, sizeof bin, "%s/bin", prefix);
    size_t own_n = join(own, sizeof own, bin, s->backend_dir, precision, name);
    if (executable(own) || !executable(out)) {
        snprintf(out, size, "%s", own);
        return own_n;
    }
    return shared;
}

static size_t backend_path(char* out, size_t size, const char* prefix, const ModelSpec* s,
                           const char* precision, const char* file) {
    char bin[1024];
    snprintf(bin, sizeof bin, "%s/bin", prefix);
    if (s->external) return join(out, size, bin, s->backend_dir, file, NULL);
    return join(out, size, bin, s->backend_dir, precision, file);
}

static size_t weights_path(char* out, size_t size, const char* prefix, const ModelSpec* s,
                           const char* precision) {
    char bin[1024];
    snprintf(bin, sizeof bin, "%s/bin", prefix);
    if (s->external) return join(out, size, prefix, s->weights, NULL, NULL);
    const char* directory = s->weights_dir ? s->weights_dir : s->backend_dir;
    return join(out, size, bin, directory, precision, s->weights);
}

static size_t vocabulary_path(char* out, size_t size, const char* prefix, const ModelSpec* s) {
    char bin[1024];
    snprintf(bin, sizeof bin, "%s/bin", prefix);
    if (!strncmp(s->template_id, "muse-", 5))
        return join(out, size, bin, s->weights_dir ? s->weights_dir : s->backend_dir,
                    "muse_vocab_aot.bin", NULL);
    if (!s->weights_dir) return 0;
    return join(out, size, bin, s->weights_dir, "qwen_vocab_aot.bin", NULL);
}

static void note_missing(Entry* e, const char* path) {
    const char* base = strrchr(path, '/');
    if (e->nmissing < 8)
        snprintf(e->missing[e->nmissing++], sizeof e->missing[0], "%s", base ? base + 1 : path);
}

static int collect(const char* prefix, Entry** out) {
    size_t capacity = sizeof MODELS / sizeof *MODELS * 3;
    Entry* entries = calloc(capacity, sizeof *entries);
    int count = 0;
    for (size_t m = 0; m < sizeof MODELS / sizeof *MODELS; m++) {
        const ModelSpec* s = &MODELS[m];
        for (size_t o = 0; o < sizeof ORDER / sizeof *ORDER; o++) {
            if (!(s->precisions & ORDER[o].bit)) continue;
            Entry* e = &entries[count++];
            e->spec = s;
            e->precision = ORDER[o].name;
            e->id_n = stored(s->single_precision
                                 ? snprintf(e->id, sizeof e->id, "%s", s->template_id)
                                 : snprintf(e->id, sizeof e->id, "%s-%s", s->template_id, ORDER[o].name),
                             sizeof e->id);
            e->label = s->external ? "fp16/q8_0" : s->single_precision ? "ternary"
                                                                       : ORDER[o].name;
            char path[1536];
            const char* tools[] = {s->create, s->input, s->output, s->shutdown};
            for (int t = 0; t < 4; t++) {
                precision_tool_path(path, sizeof path, prefix, s, ORDER[o].name, tools[t]);
                if (!executable(path)) note_missing(e, path);
            }
            backend_path(path, sizeof path, prefix, s, ORDER[o].name, s->backend);
            if (!executable(path)) note_missing(e, path);
            weights_path(path, sizeof path, prefix, s, ORDER[o].name);
            if (!regular(path)) note_missing(e, path);
            if (vocabulary_path(path, sizeof path, prefix, s) && !regular(path))
                note_missing(e, path);
            if (!strncmp(s->template_id, "muse-", 5)) {
                char bin[1024];
                snprintf(bin, sizeof bin, "%s/bin", prefix);
                join(path, sizeof path, bin, s->weights_dir ? s->weights_dir : s->backend_dir,
                     "muse_glimmer_vision_aot.bin", NULL);
                if (!regular(path)) note_missing(e, path);
            }
            backend_path(path, sizeof path, prefix, s, ORDER[o].name, s->kernels);
            if (!regular(path)) note_missing(e, path);
            e->installed = e->nmissing == 0;
        }
    }
    *out = entries;
    return count;
}

/* A concise installed-model feature summary. */
static const char* features(const ModelSpec* spec) {
    const char* template_id = spec->template_id;
    if (!strcmp(template_id, "granite-4.0-h-small") || !strncmp(template_id, "qwen3.", 6))
        return "client_tools,mcp_orchestration,history_memory";
    if (!strncmp(template_id, "muse-", 5))
        return "client_tools,mcp_orchestration,compaction";
    if (spec->compaction_context)
        return "client_tools,mcp_orchestration,history_memory,compaction";
    return "chat";
}

/* The paths of the MiniLM embedder under `prefix` (history_memory_config of moirai/model_registry.py): 1 when
 * all of its files are there. */
static int minilm(const char* prefix, char* model_dir, char* program, char* weights, size_t size) {
    char library[1536], tokenizer[1536];
    snprintf(model_dir, size, "%s/models/all-MiniLM-L6-v2", prefix);
    snprintf(program, size, "%s/bin/minilm/minilm", prefix);
    snprintf(weights, size, "%s/weights/all-MiniLM-L6-v2.aot", prefix);
    snprintf(library, sizeof library, "%s/bin/minilm/minilm.metallib", prefix);
    snprintf(tokenizer, sizeof tokenizer, "%s/tokenizer.json", model_dir);
    return executable(program) && regular(library) && regular(weights) && regular(tokenizer);
}

int registry_list(const char* prefix) {
    Entry* entries;
    int count = collect(prefix, &entries);
    int installed = 0;
    int width = 0;
    for (int i = 0; i < count; i++)
        if ((int)entries[i].id_n > width) width = (int)entries[i].id_n;
    for (int i = 0; i < count; i++) {
        Entry* e = &entries[i];
        installed += e->installed;
        char state[600];
        if (e->installed) {
            snprintf(state, sizeof state, "installed");
        } else {
            size_t used = (size_t)snprintf(state, sizeof state, "missing ");
            for (int k = 0; k < e->nmissing && k < 3; k++)
                used += (size_t)snprintf(state + used, sizeof state - used, "%s%s",
                                         k ? ", " : "", e->missing[k]);
            if (e->nmissing > 3) snprintf(state + used, sizeof state - used, " ...");
        }
        printf("%-*s  %-9s  %s  [%s]\n", width, e->id, e->label, state, features(e->spec));
    }
    char* real = expand(prefix);
    fprintf(stderr, "%d of %d models installed under %s\n", installed, count, real);
    free(real);
    free(entries);
    return 0;
}

int registry_discover(const char* prefix) {
    Entry* entries;
    int count = collect(prefix, &entries);
    Buf out = {0};
    int found = 0;
    char default_model[128] = "";
    size_t default_model_n = 0;
    buf_puts(&out, "  \"models\": {\n");
    for (int i = 0; i < count; i++) {
        Entry* e = &entries[i];
        if (!e->installed) continue;
        const ModelSpec* s = e->spec;
        char path[1536];
        size_t path_n;
        if (found++) {
            buf_puts(&out, ",\n");
        } else {
            memcpy(default_model, e->id, e->id_n + 1);
            default_model_n = e->id_n;
        }
        buf_puts(&out, "    ");
        json_put_string(&out, e->id, e->id_n);
        buf_puts(&out, ": {\n      \"chat_template\": ");
        json_put_str(&out, s->template_id);
        path_n = precision_tool_path(path, sizeof path, prefix, s, e->precision, s->create);
        buf_puts(&out, ",\n      \"session_create\": ");
        json_put_string(&out, path, path_n);
        path_n = backend_path(path, sizeof path, prefix, s, e->precision, s->backend);
        buf_puts(&out, ",\n      \"backend\": ");
        json_put_string(&out, path, path_n);
        path_n = precision_tool_path(path, sizeof path, prefix, s, e->precision, s->shutdown);
        buf_puts(&out, ",\n      \"shutdown\": ");
        json_put_string(&out, path, path_n);
        const char* frontends[] = {s->input, s->output};
        const char* keys[] = {"input_frontend", "output_frontend"};
        for (int f = 0; f < 2; f++) {
            path_n = precision_tool_path(path, sizeof path, prefix, s, e->precision, frontends[f]);
            buf_printf(&out, ",\n      \"%s\": ", keys[f]);
            if (s->external) {
                char tokenizer[1536];
                size_t tokenizer_n = stored(snprintf(tokenizer, sizeof tokenizer, "%s/%s", prefix, RWKV_TOKENIZER),
                                            sizeof tokenizer);
                buf_putc(&out, '[');
                json_put_string(&out, path, path_n);
                buf_putc(&out, ',');
                json_put_string(&out, LIT("--tokenizer"));
                buf_putc(&out, ',');
                json_put_string(&out, tokenizer, tokenizer_n);
                buf_putc(&out, ']');
            } else {
                json_put_string(&out, path, path_n);
            }
        }
        if (!strncmp(s->template_id, "qwen3.", 6)) {
            /* Granite's history search refuses ordinary requests, so it stays a choice; Qwen's leaves them alone. */
            char model_dir[1536], program[1536], weights[1536];
            if (minilm(prefix, model_dir, program, weights, sizeof model_dir)) {
                buf_puts(&out, ",\n      \"history_memory\": {\"model_dir\": ");
                json_put_str(&out, model_dir);
                buf_puts(&out, ", \"provider\": \"native\", \"native_bin\": ");
                json_put_str(&out, program);
                buf_puts(&out, ", \"native_weights\": ");
                json_put_str(&out, weights);
                buf_putc(&out, '}');
            }
        }
        if (!strncmp(s->template_id, "qwen3.", 6) || s->compaction_context) {
            char tokenizer[1536], vocabulary[1536];
            snprintf(tokenizer, sizeof tokenizer, "%s/models/%s/tokenizer.json", prefix,
                     s->asset_model ? s->asset_model : s->template_id);
            if (!vocabulary_path(vocabulary, sizeof vocabulary, prefix, s))
                tool_path(vocabulary, sizeof vocabulary, prefix, s, "qwen_vocab_aot.bin");
            if (regular(tokenizer) && regular(vocabulary)) {
                if (s->compaction_context)
                    buf_printf(&out, ",\n      \"compaction\": {\"context_tokens\": %u, "
                                   "\"reserve_tokens\": %u, \"summary_chunk_chars\": 36000, "
                                   "\"managed_only\": true, \"summary_in_session\": true, "
                                   "\"post_turn_fraction\": 0.5, ",
                               s->compaction_context, s->compaction_context / 2);
                else
                    buf_puts(&out, ",\n      \"compaction\": {\"reserve_tokens\": 6000, "
                                   "\"summary_chunk_chars\": 36000, \"managed_only\": true, "
                                   "\"summary_in_session\": true, \"post_turn_fraction\": 0.5, ");
                buf_puts(&out, "\"retrieval\": {\"mode\": \"lexical\", \"limit\": 2, "
                               "\"per_turn\": true}, \"tokenizer\": ");
                json_put_str(&out, tokenizer);
                buf_puts(&out, ", \"aot_vocabulary\": ");
                json_put_str(&out, vocabulary);
                buf_putc(&out, '}');
            }
        }
        buf_puts(&out, "\n    }");
    }
    buf_puts(&out, "\n  }\n}\n");
    free(entries);
    if (!found) {
        char* real = expand(prefix);
        fprintf(stderr, "moirai: no installed models found under %s\n", real);
        free(real);
        buf_free(&out);
        return 1;
    }
    size_t length = strlen(prefix);
    while (length > 1 && prefix[length - 1] == '/') length--;
    printf("{\n  \"default_model\": ");
    Buf json = {0};
    json_put_string(&json, default_model, default_model_n);
    printf("%s,\n  \"session_root\": \"%.*s/session\",\n  \"ready_timeout\": 900,\n"
           "  \"reply_timeout\": %d,\n%s",
           json.p, (int)length, prefix, REPLY_IDLE_SECONDS, out.p);
    buf_free(&json);
    buf_free(&out);
    return 0;
}
