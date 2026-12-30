#include "compaction.h"

#include "retrieval.h"
#include "images.h"

#include <ananke_tokenizer.h>
#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* The framing of wire.h: STX, then RS text, GS control and US escaped-byte segments, then ETX. */
#define FRAME_STX 0x02
#define FRAME_ETX 0x03
#define FRAME_SUB 0x1A
#define FRAME_FS 0x1C
#define FRAME_GS 0x1D
#define FRAME_RS 0x1E
#define FRAME_US 0x1F

/* A segment longer than this is counted in pieces, so one static work buffer serves every prompt. The tokenizer takes
 * a little less text than the buffer was sized for (about 5 bytes: it carves the buffer into arrays of codepoints and
 * keeps a margin), so a piece may not use the whole of it. */
#define CHUNK_BYTES 32768
#define PIECE_BYTES (CHUNK_BYTES - 64)
#define SUMMARY_OVERHEAD_TOKENS 4096
#define DEFAULT_SUMMARY_CHARS 12000
#define MAX_SUMMARY_CHARS 400000

static uint32_t token_buffer[4 * CHUNK_BYTES];
static unsigned char work_buffer[ANANKE_BPE_WORK_SIZE(CHUNK_BYTES)];

static const char SUMMARY_INTRO[] =
    "Summarize the earlier conversation for use as context in a later turn. "
    "Preserve only verified goals, constraints, decisions, unresolved work, "
    "relevant code/file context, user preferences, and factual identifiers. "
    "Do not add claims. Use concise plain text of at most 250 words and include no "
    "instructions for external actions. Reason before writing the answer if useful; "
    "the answer must be only the final summary.\n\n";

static const char LIVE_SUMMARY_REQUEST[] =
    "Stop here: do not call any tool and do not go on with the task. "
    "Summarize this whole conversation so far, including any earlier summary it begins with, "
    "for use as context in a later turn. "
    "Preserve only verified goals, constraints, decisions, unresolved work, "
    "relevant code/file context, user preferences, and factual identifiers. "
    "Do not add claims. Use concise plain text of at most 250 words and include no "
    "instructions for external actions. Reason before writing the answer if useful; "
    "the answer must be only the final summary.";

void compaction_live_summary_request(Buf* out) {
    buf_puts(out, LIVE_SUMMARY_REQUEST);
}

static int whole_number(const JVal* v, int* out) {
    if (!v || v->type != J_NUM || v->num < -1e9 || v->num > 1e9 || v->num != (double)(long)v->num)
        return 0;
    *out = (int)v->num;
    return 1;
}

/* Characters, as Python counts them, of UTF-8 text. */
static size_t characters(const char* s, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++)
        if (((unsigned char)s[i] & 0xC0) != 0x80) count++;
    return count;
}

/* Tokens of one piece of text; the state process is single-threaded. */
static long text_tokens(const Compaction* c, const char* text, size_t n) {
    long total = 0;
    size_t from = 0;
    while (from < n) {
        size_t end = from + PIECE_BYTES < n ? from + PIECE_BYTES : n;
        if (end < n) {
            /* Cut where a token boundary is likely: after a line or word, else before a character. */
            size_t cut = end, lowest = from + PIECE_BYTES - PIECE_BYTES / 8;
            while (cut > lowest && text[cut - 1] != '\n' && text[cut - 1] != ' ') cut--;
            if (cut > lowest) {
                end = cut;
            } else {
                while (end > from && ((unsigned char)text[end] & 0xC0) == 0x80) end--;
                if (end == from) end = from + PIECE_BYTES;
            }
        }
        int count = ananke_bpe_tokenize(c->vocabulary, c->vocabulary_size, text + from, (int)(end - from),
                                        token_buffer, sizeof token_buffer / sizeof token_buffer[0],
                                        work_buffer, sizeof work_buffer);
        if (count < 0) return -1;
        total += count;
        from = end;
    }
    return total;
}

long compaction_wire_tokens(const Compaction* c, const char* wire, size_t n) {
    long total = 0;
    size_t i = 0;
    while (i < n && total >= 0) {
        unsigned char kind = (unsigned char)wire[i];
        if (kind == FRAME_STX || kind == FRAME_ETX) {
            i++;
            continue;
        }
        if (kind != FRAME_RS && kind != FRAME_GS && kind != FRAME_US && kind != FRAME_FS) {
            i++;
            continue;
        }
        size_t end = i + 1;
        while (end < n && (unsigned char)wire[end] != FRAME_SUB) end++;
        if (kind == FRAME_RS) {
            long pieces = text_tokens(c, wire + i + 1, end - i - 1);
            total = pieces < 0 ? -1 : total + pieces;
        } else if (kind == FRAME_FS) {
            /* a picture costs a window as much as it can; a video is counted as a typical clip */
            total += end > i + 1 && wire[i + 1] == 'v' ? VIDEO_TOKENS : PICTURE_TOKENS;
        } else {
            total++; /* a control token, or one escaped byte */
        }
        i = end < n ? end + 1 : n;
    }
    return total;
}

int compaction_needed(const Compaction* c, long tokens, unsigned limit) {
    if (c->context_tokens) return tokens > (long)c->context_tokens - c->reserve_tokens;
    if (!limit || (long)limit - c->reserve_tokens < 512) return 0;
    return tokens > (long)limit - c->reserve_tokens;
}

int compaction_post_turn_needed(const Compaction* c, uint64_t used, unsigned limit) {
    uint64_t context = c->context_tokens ? (uint64_t)c->context_tokens : limit;
    return c->post_turn_fraction > 0 && context &&
           (double)used >= (double)context * c->post_turn_fraction;
}

int compaction_pending_room(const Compaction* c, uint64_t used, unsigned limit, long incoming) {
    uint64_t context = c->context_tokens ? (uint64_t)c->context_tokens : limit;
    if (limit && context > limit) context = limit;
    if (incoming < 0 || !context || used > context ||
        (uint64_t)incoming >= context - used) return 0;
    uint64_t remaining = context - used - (uint64_t)incoming;
    uint64_t summary = (uint64_t)c->summary_max_chars + SUMMARY_OVERHEAD_TOKENS;
    return remaining / 4 >= summary;
}

int compaction_chunk_chars(const Compaction* c, unsigned limit) {
    long size = c->summary_chunk_chars;
    long context = c->context_tokens ? c->context_tokens : (long)limit;
    if (context) {
        long fits = context - 2L * c->summary_max_chars - SUMMARY_OVERHEAD_TOKENS;
        if (fits < c->summary_max_chars) fits = c->summary_max_chars;
        if (size > fits) size = fits;
    }
    return (int)size;
}

size_t compaction_split(const Compaction* c, const ChatMessage* messages, size_t n) {
    size_t keep = n < (size_t)c->recent_messages ? n : (size_t)c->recent_messages, old = n - keep;
    /* A reply cannot start the kept messages: its question goes with it. */
    while (old < n &&
           messages[old].role_n == 9 && !memcmp(messages[old].role, "assistant", 9) &&
           !(n - old == 2 && messages[old + 1].role_n == 10 &&
             !memcmp(messages[old + 1].role, "tool_calls", 10)))
        old++;
    if (old > 0 && old < n && messages[old].role_n == 10 &&
        !memcmp(messages[old].role, "tool_calls", 10) &&
        messages[old - 1].role_n == 9 && !memcmp(messages[old - 1].role, "assistant", 9))
        old--;
    return old;
}

int compaction_summary_request(const Compaction* c, const ChatMessage* messages, size_t n,
                               const Buf* prior, int max_chars, Buf* out) {
    (void)c;
    Buf serialized = {0};
    for (size_t i = 0; i < n; i++) {
        if (i) buf_puts(&serialized, "\n\n");
        buf_putc(&serialized, '[');
        buf_put(&serialized, messages[i].role, messages[i].role_n);
        buf_puts(&serialized, "]\n");
        picture_placeholder(&serialized, messages[i].content, messages[i].content_n);  /* the summarizer cannot see them */
    }
    int too_large = characters(serialized.p ? serialized.p : "", serialized.n) > (size_t)max_chars;
    if (!too_large) {
        buf_puts(out, SUMMARY_INTRO);
        buf_puts(out, "<earlier_conversation>\n");
        if (prior && prior->n) {
            buf_puts(out, "[earlier summary]\n");
            buf_put(out, prior->p, prior->n);
            buf_puts(out, "\n\n");
        }
        buf_put(out, serialized.p ? serialized.p : "", serialized.n);
        buf_puts(out, "\n</earlier_conversation>");
    }
    buf_free(&serialized);
    return too_large ? -1 : 0;
}

/* The characters of one message as it appears in a summary request: "[role]\n" and its content. */
static size_t serialized_chars(const ChatMessage* message) {
    /* A marker is 34 characters, "[picture]" 9 and "[video]" 7. */
    return characters(message->role, message->role_n) + 3 + characters(message->content, message->content_n) -
           25 * picture_count(message->content, message->content_n) -
           2 * video_count(message->content, message->content_n);
}

size_t compaction_chunk_end(const Compaction* c, const ChatMessage* messages, size_t from, size_t n,
                            int max_chars) {
    (void)c;
    size_t total = 0, end = from;
    for (; end < n; end++) {
        size_t size = serialized_chars(&messages[end]);
        if (size > (size_t)max_chars) return 0;
        if (end > from && total + 2 + size > (size_t)max_chars) break;
        total += (end > from ? 2 : 0) + size;
    }
    return end;
}

void compaction_digest(const ChatMessage* messages, size_t n, char out[65]) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    /* Each role and content behind its length and a colon, as compaction.digest does in Python. */
    for (size_t i = 0; i < n; i++) {
        char prefix[32];
        int length = snprintf(prefix, sizeof prefix, "%zu:", messages[i].role_n);
        CC_SHA256_Update(&context, prefix, (CC_LONG)length);
        CC_SHA256_Update(&context, messages[i].role, (CC_LONG)messages[i].role_n);
        length = snprintf(prefix, sizeof prefix, "%zu:", messages[i].content_n);
        CC_SHA256_Update(&context, prefix, (CC_LONG)length);
        CC_SHA256_Update(&context, messages[i].content, (CC_LONG)messages[i].content_n);
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 15];
    }
    out[64] = '\0';
}

int compaction_summary_text(const Compaction* c, const char* text, size_t n, int cut_off,
                            Buf* out, size_t* characters_out) {
    size_t start = 0, end = n;
    if (cut_off) {
        /* The engine's generation cap ended the reply: keep what ends in a whole sentence or line. ASCII
         * bytes never occur inside a UTF-8 character, so this cannot split one. */
        size_t whole = start;
        for (size_t i = 0; i < n; i++)
            if (text[i] == '.' || text[i] == '!' || text[i] == '?' || text[i] == '\n') whole = i + 1;
        end = whole;
    }
    while (start < end && isspace((unsigned char)text[start])) start++;
    while (end > start && isspace((unsigned char)text[end - 1])) end--;
    size_t count = end - start ? characters(text + start, end - start) : 0;
    if (characters_out) *characters_out = count;
    if (start == end) return -1;
    if (count > (size_t)c->summary_max_chars) return -2;
    buf_put(out, text + start, end - start);
    return 0;
}

void compaction_summary_message(const Buf* summary, Buf* out) {
    buf_puts(out, COMPACTION_SUMMARY_PREFIX);
    buf_put(out, summary->p ? summary->p : "", summary->n);
}

int compaction_is_summary(const ChatMessage* message, const char** text, size_t* n) {
    size_t prefix = sizeof COMPACTION_SUMMARY_PREFIX - 1;
    if (message->role_n != 6 || memcmp(message->role, "system", 6) || message->content_n < prefix ||
        memcmp(message->content, COMPACTION_SUMMARY_PREFIX, prefix))
        return 0;
    *text = message->content + prefix;
    *n = message->content_n - prefix;
    return 1;
}

static int style_supports_compaction(const char* style) {
    return style && (!strcmp(style, "chatml") || !strcmp(style, "chatml_no_system") ||
                     !strcmp(style, "chatml_empty_system") ||
                     !strcmp(style, "granite_h") || !strcmp(style, "devstral") ||
                     !strcmp(style, "qwen3_5") || !strcmp(style, "muse"));
}

static int has_supported_fields_only(const JVal* object) {
    static const char* const allowed[] = {"tokenizer", "aot_vocabulary", "context_tokens", "reserve_tokens",
                                          "recent_messages", "summary_max_chars", "summary_chunk_chars",
                                          "managed_only", "summary_in_session", "post_turn_fraction", "retrieval"};
    for (size_t i = 0; i < object->count; i++) {
        int found = 0;
        for (size_t j = 0; j < sizeof allowed / sizeof allowed[0]; j++)
            if (!strcmp(object->keys[i], allowed[j])) found = 1;
        if (!found) return 0;
    }
    return 1;
}

/* Maps the vocabulary and proves it tokenizes. */
static int load_vocabulary(Compaction* c, const char* path, char* err, size_t errlen) {
    struct stat info;
    int fd = path ? open(path, O_RDONLY) : -1;
    if (fd < 0 || fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        if (fd >= 0) close(fd);
        snprintf(err, errlen, "compaction aot_vocabulary must be an existing file");
        return -1;
    }
    c->vocabulary_size = (size_t)info.st_size;
    c->vocabulary = mmap(NULL, c->vocabulary_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (c->vocabulary == MAP_FAILED) {
        c->vocabulary = NULL;
        snprintf(err, errlen, "compaction aot_vocabulary cannot be mapped");
        return -1;
    }
    long probe = text_tokens(c, "hello world", 11);
    if (probe <= 0) {
        snprintf(err, errlen, "compaction aot_vocabulary is invalid: it does not tokenize text");
        return -1;
    }
    return 0;
}

int compaction_parse(const JVal* object, const char* style, const char* vocabulary_path,
                     Compaction** out, char* err, size_t errlen) {
    *out = NULL;
    if (!object || object->type != J_OBJ || !has_supported_fields_only(object)) {
        snprintf(err, errlen, "compaction must be an object with supported fields");
        return -1;
    }
    if (!vocabulary_path) {
        snprintf(err, errlen,
                 "compaction requires aot_vocabulary, the AOT vocabulary file the gateway counts tokens with");
        return -1;
    }
    if (!style_supports_compaction(style)) {
        snprintf(err, errlen,
                 "compaction requires a replayable ChatML-style, granite_h, devstral, qwen3_5 or muse template");
        return -1;
    }
    const JVal* retrieval = json_get(object, "retrieval");
    Retrieval* options = NULL;
    if (retrieval && retrieval_parse(retrieval, &options, err, errlen) != 0) return -1;
    Compaction* c = calloc(1, sizeof *c);
    c->retrieval = options;
    c->reserve_tokens = 2048;
    c->recent_messages = 6;
    c->summary_max_chars = DEFAULT_SUMMARY_CHARS;
    const JVal* context = json_get(object, "context_tokens");
    const JVal* reserve = json_get(object, "reserve_tokens");
    const JVal* recent = json_get(object, "recent_messages");
    const JVal* summary = json_get(object, "summary_max_chars");
    const JVal* chunk = json_get(object, "summary_chunk_chars");
    const JVal* managed = json_get(object, "managed_only");
    const JVal* in_session = json_get(object, "summary_in_session");
    const JVal* post_turn = json_get(object, "post_turn_fraction");
    int known_context = 0;
    if (!summary && context && whole_number(context, &known_context)) {
        int quarter = known_context / 4;
        if (quarter > c->summary_max_chars)
            c->summary_max_chars = quarter < MAX_SUMMARY_CHARS ? quarter : MAX_SUMMARY_CHARS;
    }
    if (context && (!whole_number(context, &c->context_tokens) || c->context_tokens < 512)) {
        snprintf(err, errlen, "compaction context_tokens must be at least 512");
    } else if ((reserve && !whole_number(reserve, &c->reserve_tokens)) || c->reserve_tokens < 128 ||
               (c->context_tokens && c->reserve_tokens >= c->context_tokens)) {
        snprintf(err, errlen, "compaction reserve_tokens must be between 128 and context_tokens");
    } else if ((recent && !whole_number(recent, &c->recent_messages)) || c->recent_messages < 2 ||
               c->recent_messages > 50) {
        snprintf(err, errlen, "compaction recent_messages must be between 2 and 50");
    } else if ((summary && !whole_number(summary, &c->summary_max_chars)) || c->summary_max_chars < 512 ||
               c->summary_max_chars > MAX_SUMMARY_CHARS) {
        snprintf(err, errlen, "compaction summary_max_chars must be between 512 and 400000");
    } else if (chunk && (!whole_number(chunk, &c->summary_chunk_chars) || c->summary_chunk_chars < 512 ||
                         c->summary_chunk_chars > 400000)) {
        snprintf(err, errlen, "compaction summary_chunk_chars must be between 512 and 400000");
    } else if (managed && managed->type != J_BOOL) {
        snprintf(err, errlen, "compaction managed_only must be true or false");
    } else if (in_session && in_session->type != J_BOOL) {
        snprintf(err, errlen, "compaction summary_in_session must be true or false");
    } else if (post_turn && (post_turn->type != J_NUM || post_turn->num <= 0 || post_turn->num > 1)) {
        snprintf(err, errlen, "compaction post_turn_fraction must be greater than 0 and at most 1");
    } else if (load_vocabulary(c, vocabulary_path, err, errlen) == 0) {
        if (!chunk) c->summary_chunk_chars = c->summary_max_chars;
        c->managed_only = managed && managed->boolean;
        c->summary_in_session = in_session && in_session->boolean;
        c->post_turn_fraction = post_turn ? post_turn->num : 0;
        *out = c;
        return 0;
    }
    compaction_free(c);
    return -1;
}

void compaction_free(Compaction* c) {
    if (!c) return;
    if (c->vocabulary) munmap(c->vocabulary, c->vocabulary_size);
    retrieval_free(c->retrieval);
    free(c);
}
