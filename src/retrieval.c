#include "retrieval.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "history.h"

#define CONTEXT_CHARS 300 /* text kept either side of the best chunk of a message */
#define WHOLE_CHARS 1500  /* most of a message kept when no chunk is known (a words-only match) */
#define DEFAULT_LIMIT 2
#define DEFAULT_MIN_SCORE 0.25

static int is_string(const JVal* v) { return v && v->type == J_STR; }
static int is_path(const JVal* v) { return is_string(v) && v->len > 0; }
static int names(const JVal* v, const char* text) { return is_string(v) && !strcmp(v->str, text); }

int retrieval_parse(const JVal* object, Retrieval** out, char* err, size_t errlen) {
    static const char* const allowed[] = {"model_dir", "provider", "native_bin", "native_weights",
                                          "limit",     "mode",     "min_score",  "per_turn"};
    *out = NULL;
    int supported = object && object->type == J_OBJ;
    for (size_t i = 0; supported && i < object->count; i++) {
        int known = 0;
        for (size_t k = 0; k < sizeof allowed / sizeof *allowed; k++) known = known || !strcmp(object->keys[i], allowed[k]);
        supported = known;
    }
    if (!supported) {
        snprintf(err, errlen, "compaction retrieval must be an object with supported fields");
        return -1;
    }
    const JVal* mode = json_get(object, "mode");
    int kind = RETRIEVAL_HYBRID;
    if (names(mode, "lexical")) kind = RETRIEVAL_LEXICAL;
    else if (names(mode, "semantic")) kind = RETRIEVAL_SEMANTIC;
    else if (mode && !names(mode, "hybrid")) {
        snprintf(err, errlen, "compaction retrieval mode must be lexical, semantic or hybrid");
        return -1;
    }
    const JVal* provider = json_get(object, "provider");
    int native = !provider || names(provider, "native");
    if (!native && !names(provider, "python")) {
        snprintf(err, errlen, "compaction retrieval provider must be native or python");
        return -1;
    }
    const JVal* model_dir = json_get(object, "model_dir");
    const JVal* bin = json_get(object, "native_bin");
    const JVal* weights = json_get(object, "native_weights");
    if (kind != RETRIEVAL_LEXICAL) { /* matching by words needs no embedder */
        if (!is_path(model_dir)) {
            snprintf(err, errlen, "compaction retrieval requires a local MiniLM model_dir");
            return -1;
        }
        if (native && !(is_path(bin) && is_path(weights))) {
            snprintf(err, errlen, "native compaction retrieval requires native_bin and native_weights");
            return -1;
        }
        if (!native && (bin || weights)) {
            snprintf(err, errlen, "native paths require the native retrieval provider");
            return -1;
        }
        if (!native) {
            snprintf(err, errlen, "compaction retrieval provider python is not available in the C gateway");
            return -1;
        }
    }
    const JVal* per_turn = json_get(object, "per_turn");
    if (per_turn && per_turn->type != J_BOOL) {
        snprintf(err, errlen, "compaction retrieval per_turn must be true or false");
        return -1;
    }
    const JVal* limit = json_get(object, "limit");
    if (limit && (limit->type != J_NUM || limit->num != floor(limit->num) || limit->num < 1 || limit->num > 8)) {
        snprintf(err, errlen, "compaction retrieval limit must be between 1 and 8");
        return -1;
    }
    const JVal* score = json_get(object, "min_score");
    if (score && (score->type != J_NUM || !(score->num >= 0 && score->num <= 1))) {
        snprintf(err, errlen, "compaction retrieval min_score must be between 0 and 1");
        return -1;
    }
    Retrieval* r = calloc(1, sizeof *r);
    r->mode = kind;
    r->limit = limit ? (int)limit->num : DEFAULT_LIMIT;
    r->min_score = score ? score->num : DEFAULT_MIN_SCORE;
    r->per_turn = per_turn && per_turn->boolean;
    if (kind != RETRIEVAL_LEXICAL) {
        r->model_dir = strdup(model_dir->str);
        r->native_bin = strdup(bin->str);
        r->native_weights = strdup(weights->str);
    }
    *out = r;
    return 0;
}

void retrieval_free(Retrieval* r) {
    if (!r) return;
    free(r->model_dir);
    free(r->native_bin);
    free(r->native_weights);
    free(r);
}

/* ---- words: BM25 over [a-z0-9]+, as moirai/retrieval.py lexical() ---- */

static const char* const STOP[] = {"a",    "an",   "and",   "are",   "as",    "at",  "be",   "by",   "did",  "do",
                                   "does", "for",  "from",  "has",   "have",  "i",   "in",   "is",   "it",   "me",
                                   "my",   "of",   "on",    "or",    "our",   "that", "the", "this", "to",   "was",
                                   "we",   "what", "when",  "where", "which", "who", "you",  "your", "say",  "said",
                                   "must", "never"};

static int is_stop(const char* word, size_t n) {
    for (size_t i = 0; i < sizeof STOP / sizeof *STOP; i++)
        if (strlen(STOP[i]) == n && !memcmp(STOP[i], word, n)) return 1;
    return 0;
}

static int word_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

#define MAX_WORD 512 /* a question is cut at RETRIEVAL_QUERY_CHARS, so no query word is longer */

/* The next word at or after *at, lowercased into out (up to MAX_WORD bytes); its full length, or 0 when none. */
static size_t next_word(const char* text, size_t n, size_t* at, char* out) {
    size_t i = *at;
    while (i < n && !word_byte((unsigned char)text[i])) i++;
    size_t length = 0;
    for (; i < n && word_byte((unsigned char)text[i]); i++, length++)
        if (length < MAX_WORD) out[length] = (char)(text[i] >= 'A' && text[i] <= 'Z' ? text[i] + 32 : text[i]);
    *at = i;
    return length;
}

typedef struct {
    size_t position;
    double score;
} Ranked;

static int ranked_order(const void* a, const void* b) {
    const Ranked* x = a;
    const Ranked* y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return x->position < y->position ? -1 : x->position > y->position;
}

typedef struct {
    char text[MAX_WORD + 1];
    size_t length;
} Term;

/* BM25 of every message that shares a word with the query, best first; *found counts them. */
static Ranked* lexical(const char* const* texts, const size_t* sizes, size_t count, const char* query,
                       size_t query_n, size_t* found) {
    *found = 0;
    Term* terms = NULL;
    size_t nterms = 0, at = 0, length;
    char word[MAX_WORD];
    while ((length = next_word(query, query_n, &at, word)) > 0) {
        if (length > MAX_WORD || is_stop(word, length)) continue;
        terms = realloc(terms, (nterms + 1) * sizeof *terms);
        memcpy(terms[nterms].text, word, length);
        terms[nterms++].length = length;
    }
    if (!nterms || !count) {
        free(terms);
        return NULL;
    }
    /* frequency[d * nterms + t] counts term t in message d; a repeated term counts again, as in Python. */
    size_t* frequency = calloc(count * nterms, sizeof *frequency);
    size_t* lengths = calloc(count, sizeof *lengths);
    size_t total = 0;
    for (size_t d = 0; d < count; d++) {
        at = 0;
        while ((length = next_word(texts[d], sizes[d], &at, word)) > 0) {
            lengths[d]++;
            for (size_t t = 0; length <= MAX_WORD && t < nterms; t++)
                if (terms[t].length == length && !memcmp(terms[t].text, word, length)) frequency[d * nterms + t]++;
        }
        total += lengths[d];
    }
    double average = (double)total / (double)count;
    if (average == 0) average = 1.0;
    size_t* containing = calloc(nterms, sizeof *containing);
    for (size_t t = 0; t < nterms; t++) {
        /* Python counts documents per distinct term, whichever copy of it is asked about. */
        for (size_t d = 0; d < count; d++) containing[t] += frequency[d * nterms + t] > 0;
    }
    Ranked* scored = calloc(count, sizeof *scored);
    for (size_t d = 0; d < count; d++) {
        double score = 0;
        for (size_t t = 0; t < nterms; t++) {
            double f = (double)frequency[d * nterms + t];
            if (f == 0) continue;
            double idf = log(1 + ((double)count - (double)containing[t] + 0.5) / ((double)containing[t] + 0.5));
            score += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * (double)lengths[d] / average));
        }
        if (score > 0) scored[(*found)++] = (Ranked){d, score};
    }
    qsort(scored, *found, sizeof *scored, ranked_order);
    free(terms);
    free(frequency);
    free(lengths);
    free(containing);
    return scored;
}

/* ---- the choice ---- */

static size_t chars_of(const char* text, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++) count += ((unsigned char)text[i] & 0xC0) != 0x80;
    return count;
}

/* The byte offset of the `chars`th character of text, or n when it is shorter. */
static size_t byte_of(const char* text, size_t n, size_t chars) {
    for (size_t i = 0; i < n; i++)
        if (((unsigned char)text[i] & 0xC0) != 0x80 && chars-- == 0) return i;
    return n;
}

static int position_order(const void* a, const void* b) {
    size_t x = *(const size_t*)a, y = *(const size_t*)b;
    return x < y ? -1 : x > y;
}

/* Fills order with the positions to offer, best first; returns how many. */
static size_t choose(const Retrieval* r, size_t count, const SemanticHit* hits, size_t nmeaning,
                     const Ranked* words, size_t nwords, size_t* order) {
    size_t picked = 0;
    if (r->mode == RETRIEVAL_LEXICAL) {
        for (size_t i = 0; i < nwords; i++) order[picked++] = words[i].position;
    } else if (r->mode == RETRIEVAL_SEMANTIC) {
        for (size_t i = 0; i < nmeaning; i++) order[picked++] = hits[i].position;
    } else {
        /* Reciprocal rank fusion: a message both rankings like beats one that only one of them likes. */
        double* fused = calloc(count, sizeof *fused);
        unsigned char* present = calloc(count, 1);
        Ranked* ranking = calloc(count, sizeof *ranking);
        for (size_t i = 0; i < nmeaning; i++) {
            fused[hits[i].position] += 1.0 / (10.0 + (double)i);
            present[hits[i].position] = 1;
        }
        for (size_t i = 0; i < nwords && i < (size_t)r->limit * 3; i++) {
            fused[words[i].position] += 1.0 / (10.0 + (double)i);
            present[words[i].position] = 1;
        }
        for (size_t p = 0; p < count; p++)
            if (present[p]) ranking[picked++] = (Ranked){p, fused[p]};
        qsort(ranking, picked, sizeof *ranking, ranked_order);
        for (size_t i = 0; i < picked; i++) order[i] = ranking[i].position;
        free(fused);
        free(present);
        free(ranking);
    }
    return picked < (size_t)r->limit ? picked : (size_t)r->limit;
}

int retrieval_excerpts(const Retrieval* r, const ChatMessage* messages, size_t n, const char* question,
                       size_t question_n, const char* subject, Buf* out, char* err, size_t errlen) {
    const char** texts = calloc(n ? n : 1, sizeof *texts);
    const ChatMessage** source = calloc(n ? n : 1, sizeof *source);
    size_t* sizes = calloc(n ? n : 1, sizeof *sizes);
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        if (messages[i].role_n == 6 && !memcmp(messages[i].role, "system", 6)) continue;
        texts[count] = messages[i].content;
        sizes[count] = messages[i].content_n;
        source[count++] = &messages[i];
    }
    question_n = byte_of(question, question_n, RETRIEVAL_QUERY_CHARS);
    SemanticHit* hits = NULL;
    size_t nhits = 0, nmeaning = 0, nwords = 0, picked = 0;
    Ranked* words = NULL;
    size_t* order = calloc(count ? count : 1, sizeof *order);
    int rc = 0;
    if (count && r->mode != RETRIEVAL_LEXICAL)
        rc = history_semantic(r->model_dir, r->native_bin, r->native_weights, texts, sizes, count, question,
                              question_n, &hits, &nhits, err, errlen);
    if (rc == 0 && count) {
        while (nmeaning < nhits && hits[nmeaning].score >= r->min_score) nmeaning++;
        if (r->mode != RETRIEVAL_SEMANTIC) words = lexical(texts, sizes, count, question, question_n, &nwords);
        picked = choose(r, count, hits, nmeaning, words, nwords, order);
        qsort(order, picked, sizeof *order, position_order);
        for (size_t i = 0; i < picked; i++) {
            const ChatMessage* message = source[order[i]];
            size_t start = 0, end = 0, length = chars_of(message->content, message->content_n);
            for (size_t k = 0; k < nhits; k++)
                if (hits[k].position == order[i]) {
                    start = hits[k].start;
                    end = hits[k].end;
                }
            if (end) {
                start = start > CONTEXT_CHARS ? start - CONTEXT_CHARS : 0;
                end = end + CONTEXT_CHARS < length ? end + CONTEXT_CHARS : length;
            } else {
                end = length < WHOLE_CHARS ? length : WHOLE_CHARS;
            }
            size_t from = byte_of(message->content, message->content_n, start);
            size_t to = byte_of(message->content, message->content_n, end);
            if (i == 0)
                buf_printf(out,
                           "Earlier messages that may be relevant to %s (as they were said; they may not bear on "
                           "it):\n",
                           subject);
            else
                buf_puts(out, "\n\n");
            buf_putc(out, '[');
            buf_put(out, message->role, message->role_n);
            buf_puts(out, "]\n");
            buf_put(out, message->content + from, to - from);
        }
    }
    free(hits);
    free(words);
    free(order);
    free(texts);
    free(source);
    free(sizes);
    return rc;
}
