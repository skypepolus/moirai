#include "wordpiece.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wordpiece_tables.h"

#define MAX_WORD_CHARS 100

/*
 * The vocabulary is two path-compressed (radix) tries over UTF-8 bytes: one for
 * tokens that start a word and one for "##" continuations, with the prefix
 * dropped. Edge labels point into the token strings, which live as long as the
 * tokenizer. A longest match is a single walk down the trie.
 */
typedef struct Node Node;

typedef struct {
    const char* label;
    size_t len;
    Node* child;
} Edge;

struct Node {
    int id; /* -1 unless a token ends here */
    Edge* edges;
    size_t count, capacity;
};

struct WordPiece {
    char** tokens;
    size_t* lengths; /* of each token */
    Node* start;
    Node* cont;
};

static Node* node_new(void) {
    Node* node = calloc(1, sizeof *node);
    if (node) node->id = -1;
    return node;
}

static void node_free(Node* node) {
    if (!node) return;
    for (size_t i = 0; i < node->count; i++) node_free(node->edges[i].child);
    free(node->edges);
    free(node);
}

static Edge* find_edge(const Node* node, unsigned char byte) {
    for (size_t i = 0; i < node->count; i++)
        if ((unsigned char)node->edges[i].label[0] == byte) return &node->edges[i];
    return NULL;
}

static int add_edge(Node* node, const char* label, size_t len, Node* child) {
    if (node->count == node->capacity) {
        size_t capacity = node->capacity ? node->capacity * 2 : 2;
        Edge* edges = realloc(node->edges, capacity * sizeof *edges);
        if (!edges) return -1;
        node->edges = edges;
        node->capacity = capacity;
    }
    node->edges[node->count++] = (Edge){label, len, child};
    return 0;
}

/* Returns -1 for a duplicate key or when out of memory. */
static int trie_insert(Node* node, const char* key, size_t len, int id) {
    for (;;) {
        if (len == 0) {
            if (node->id >= 0) return -1;
            node->id = id;
            return 0;
        }
        Edge* edge = find_edge(node, (unsigned char)key[0]);
        if (!edge) {
            Node* leaf = node_new();
            if (!leaf) return -1;
            leaf->id = id;
            return add_edge(node, key, len, leaf);
        }
        size_t common = 0;
        while (common < edge->len && common < len && edge->label[common] == key[common]) common++;
        if (common < edge->len) {
            Node* middle = node_new();
            if (!middle || add_edge(middle, edge->label + common, edge->len - common, edge->child)) return -1;
            edge->len = common;
            edge->child = middle;
        }
        node = edge->child;
        key += common;
        len -= common;
    }
}

static size_t encode_utf8(uint32_t c, char bytes[4]) {
    if (c < 0x80) {
        bytes[0] = (char)c;
        return 1;
    }
    if (c < 0x800) {
        bytes[0] = (char)(0xC0 | c >> 6);
        bytes[1] = (char)(0x80 | (c & 63));
        return 2;
    }
    if (c < 0x10000) {
        bytes[0] = (char)(0xE0 | c >> 12);
        bytes[1] = (char)(0x80 | ((c >> 6) & 63));
        bytes[2] = (char)(0x80 | (c & 63));
        return 3;
    }
    bytes[0] = (char)(0xF0 | c >> 18);
    bytes[1] = (char)(0x80 | ((c >> 12) & 63));
    bytes[2] = (char)(0x80 | ((c >> 6) & 63));
    bytes[3] = (char)(0x80 | (c & 63));
    return 4;
}

/* The longest prefix of chars that is a token in the trie; id is -1 when none is. */
static void longest(const Node* root, const uint32_t* chars, size_t count, size_t* length, int* id) {
    const Node* node = root;
    const Edge* edge = NULL;
    size_t offset = 0;
    *length = 0;
    *id = -1;
    for (size_t i = 0; i < count; i++) {
        char bytes[4];
        size_t size = encode_utf8(chars[i], bytes);
        for (size_t k = 0; k < size; k++) {
            unsigned char byte = (unsigned char)bytes[k];
            if (edge) {
                if ((unsigned char)edge->label[offset] != byte) return;
                offset++;
            } else {
                edge = find_edge(node, byte);
                if (!edge) return;
                offset = 1;
            }
            if (offset == edge->len) {
                node = edge->child;
                edge = NULL;
            }
        }
        if (!edge && node->id >= 0) {
            *length = i + 1;
            *id = node->id;
        }
    }
}

WordPiece* wordpiece_load(const char* vocab_path, char* err, size_t errlen) {
    FILE* file = fopen(vocab_path, "r");
    if (!file) {
        snprintf(err, errlen, "cannot read %s", vocab_path);
        return NULL;
    }
    WordPiece* t = calloc(1, sizeof *t);
    t->tokens = calloc(WORDPIECE_VOCAB, sizeof *t->tokens);
    t->lengths = calloc(WORDPIECE_VOCAB, sizeof *t->lengths);
    t->start = node_new();
    t->cont = node_new();
    char line[1024];
    size_t count = 0;
    int ok = t->start && t->cont;
    while (ok && fgets(line, sizeof line, file)) {
        size_t length = strlen(line);
        while (length && (line[length - 1] == '\n' || line[length - 1] == '\r' ||
                          line[length - 1] == ' ' || line[length - 1] == '\t'))
            length--;
        if (count == WORDPIECE_VOCAB || (length == sizeof line - 1 && line[length - 1] != '\n')) {
            ok = 0;
            break;
        }
        t->tokens[count] = str_dup_n(line, length);
        t->lengths[count] = length;
        count++;
    }
    fclose(file);
    if (ok && count == WORDPIECE_VOCAB) {
        for (size_t i = 0; i < count && ok; i++) {
            const char* token = t->tokens[i];
            size_t size = t->lengths[i];
            Node* root = t->start;
            if (size >= 2 && token[0] == '#' && token[1] == '#') {
                root = t->cont;
                token += 2;
                size -= 2;
            }
            /* An empty piece can never be produced from text, so it is not stored. */
            if (size && trie_insert(root, token, size, (int)i)) ok = 0;
        }
    } else {
        ok = 0;
    }
    if (ok && (strcmp(t->tokens[WORDPIECE_UNK], "[UNK]") || strcmp(t->tokens[WORDPIECE_CLS], "[CLS]") ||
               strcmp(t->tokens[WORDPIECE_SEP], "[SEP]")))
        ok = 0;
    if (!ok) {
        snprintf(err, errlen, "%s is not the %d-token BERT vocabulary", vocab_path, WORDPIECE_VOCAB);
        wordpiece_free(t);
        return NULL;
    }
    return t;
}

void wordpiece_free(WordPiece* t) {
    if (!t) return;
    for (size_t i = 0; i < WORDPIECE_VOCAB; i++) free(t->tokens[i]);
    free(t->tokens);
    free(t->lengths);
    node_free(t->start);
    node_free(t->cont);
    free(t);
}

int utf8_decode(const char* text, size_t size, uint32_t** out, size_t* count) {
    uint32_t* points = malloc((size + 1) * sizeof *points);
    size_t n = 0;
    const unsigned char* s = (const unsigned char*)text;
    for (size_t i = 0; i < size;) {
        uint32_t c = s[i];
        size_t extra = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : 4;
        if (extra == 4 || i + extra >= size + (extra == 0)) {
            free(points);
            return -1;
        }
        if (extra) c &= (0x3Fu >> extra);
        for (size_t k = 1; k <= extra; k++) {
            if ((s[i + k] & 0xC0) != 0x80) {
                free(points);
                return -1;
            }
            c = (c << 6) | (s[i + k] & 0x3F);
        }
        if ((extra == 1 && c < 0x80) || (extra == 2 && c < 0x800) || (extra == 3 && c < 0x10000) ||
            c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) {
            free(points);
            return -1;
        }
        points[n++] = c;
        i += extra + 1;
    }
    *out = points;
    *count = n;
    return 0;
}

static void put_code_point(Buf* out, uint32_t c) {
    char bytes[4];
    buf_put(out, bytes, encode_utf8(c, bytes));
}

void utf8_put(Buf* out, const uint32_t* text, size_t start, size_t end) {
    for (size_t i = start; i < end; i++) put_code_point(out, text[i]);
}

static int in_ranges(const uint32_t (*table)[2], size_t count, uint32_t c) {
    size_t low = 0, high = count;
    while (low < high) {
        size_t mid = (low + high) / 2;
        if (c < table[mid][0]) high = mid;
        else if (c > table[mid][1]) low = mid + 1;
        else return 1;
    }
    return 0;
}

static const uint32_t* find_row(const uint32_t* rows, size_t stride, size_t count, uint32_t c) {
    size_t low = 0, high = count;
    while (low < high) {
        size_t mid = (low + high) / 2;
        uint32_t key = rows[mid * stride];
        if (c < key) high = mid;
        else if (c > key) low = mid + 1;
        else return rows + mid * stride;
    }
    return NULL;
}

static int is_whitespace(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

static int is_chinese(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) ||
           (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

static int is_punctuation(uint32_t c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) ||
           (c >= 123 && c <= 126) ||
           in_ranges(punctuation_ranges, PUNCTUATION_RANGES_COUNT, c);
}

typedef struct {
    uint32_t* chars;
    size_t* origins;
    size_t count, capacity;
} Normalized;

static int normalized_put(Normalized* n, uint32_t c, size_t origin) {
    if (n->count == n->capacity) {
        size_t capacity = n->capacity ? n->capacity * 2 : 64;
        uint32_t* chars = realloc(n->chars, capacity * sizeof *chars);
        if (!chars) return -1;
        n->chars = chars;
        size_t* origins = realloc(n->origins, capacity * sizeof *origins);
        if (!origins) return -1;
        n->origins = origins;
        n->capacity = capacity;
    }
    n->chars[n->count] = c;
    n->origins[n->count++] = origin;
    return 0;
}

static uint32_t combining_class(uint32_t c) {
    size_t low = 0, high = COMBINING_CLASSES_COUNT;
    while (low < high) {
        size_t mid = (low + high) / 2;
        if (c < combining_classes[mid][0]) high = mid;
        else if (c > combining_classes[mid][1]) low = mid + 1;
        else return combining_classes[mid][2];
    }
    return 0;
}

/* Canonical decomposition of c; returns the number of code points written. */
static size_t decompose(uint32_t c, uint32_t parts[DECOMPOSITIONS_WIDTH > 3 ? DECOMPOSITIONS_WIDTH : 3]) {
    if (c >= 0xAC00 && c <= 0xD7A3) {
        uint32_t index = c - 0xAC00;
        size_t count = 0;
        parts[count++] = 0x1100 + index / 588;
        parts[count++] = 0x1161 + (index % 588) / 28;
        if (index % 28) parts[count++] = 0x11A7 + index % 28;
        return count;
    }
    const uint32_t* row = find_row(&decompositions[0][0], DECOMPOSITIONS_WIDTH + 2,
                                   DECOMPOSITIONS_COUNT, c);
    if (!row) {
        parts[0] = c;
        return 1;
    }
    for (uint32_t k = 0; k < row[1]; k++) parts[k] = row[2 + k];
    return row[1];
}

/* NFD: decompose, then order runs of combining marks by class, leaving offsets in place. */
static int decompose_all(const Normalized* in, Normalized* out) {
    uint32_t parts[DECOMPOSITIONS_WIDTH > 3 ? DECOMPOSITIONS_WIDTH : 3];
    for (size_t i = 0; i < in->count; i++) {
        size_t count = decompose(in->chars[i], parts);
        for (size_t k = 0; k < count; k++)
            if (normalized_put(out, parts[k], in->origins[i])) return -1;
    }
    for (size_t i = 1; i < out->count; i++) {
        for (size_t j = i; j > 0; j--) {
            uint32_t before = combining_class(out->chars[j - 1]), after = combining_class(out->chars[j]);
            if (!after || !before || before <= after) break;
            uint32_t c = out->chars[j];
            out->chars[j] = out->chars[j - 1];
            out->chars[j - 1] = c;
        }
    }
    return 0;
}

static int normalize(const uint32_t* text, size_t start, size_t end, Normalized* n) {
    Normalized cleaned = {0}, decomposed = {0};
    int rc = 0;
    for (size_t i = start; rc == 0 && i < end; i++) {
        uint32_t c = text[i];
        if (c != '\t' && c != '\n' && c != '\r' &&
            (c == 0 || c == 0xFFFD || in_ranges(other_ranges, OTHER_RANGES_COUNT, c)))
            continue;
        if (is_whitespace(c)) c = ' ';
        if (is_chinese(c))
            rc = normalized_put(&cleaned, ' ', i) || normalized_put(&cleaned, c, i) ||
                 normalized_put(&cleaned, ' ', i);
        else
            rc = normalized_put(&cleaned, c, i);
    }
    if (rc == 0) rc = decompose_all(&cleaned, &decomposed);
    for (size_t i = 0; rc == 0 && i < decomposed.count; i++) {
        uint32_t c = decomposed.chars[i];
        if (in_ranges(mark_ranges, MARK_RANGES_COUNT, c)) continue;
        const uint32_t* row = find_row(&lowercase[0][0], LOWERCASE_WIDTH + 2, LOWERCASE_COUNT, c);
        if (!row) {
            rc = normalized_put(n, c, decomposed.origins[i]);
            continue;
        }
        for (uint32_t k = 0; rc == 0 && k < row[1]; k++)
            rc = normalized_put(n, row[2 + k], decomposed.origins[i]);
    }
    free(cleaned.chars);
    free(cleaned.origins);
    free(decomposed.chars);
    free(decomposed.origins);
    return rc;
}

static int push(WordPieceTokens* out, size_t* capacity, uint32_t id, size_t start, size_t end) {
    if (out->count == *capacity) {
        size_t bigger = *capacity ? *capacity * 2 : 64;
        uint32_t* ids = realloc(out->ids, bigger * sizeof *ids);
        if (!ids) return -1;
        out->ids = ids;
        size_t* starts = realloc(out->starts, bigger * sizeof *starts);
        if (!starts) return -1;
        out->starts = starts;
        size_t* ends = realloc(out->ends, bigger * sizeof *ends);
        if (!ends) return -1;
        out->ends = ends;
        *capacity = bigger;
    }
    out->ids[out->count] = id;
    out->starts[out->count] = start;
    out->ends[out->count++] = end;
    return 0;
}

static int encode_word(const WordPiece* t, const Normalized* n, size_t first, size_t last,
                       WordPieceTokens* out, size_t* capacity) {
    size_t length = last - first;
    size_t word_start = n->origins[first], word_end = n->origins[last - 1] + 1;
    size_t mark = out->count;
    if (length > MAX_WORD_CHARS) return push(out, capacity, WORDPIECE_UNK, word_start, word_end);
    for (size_t start = 0; start < length;) {
        size_t matched;
        int id;
        longest(start ? t->cont : t->start, n->chars + first + start, length - start, &matched, &id);
        if (id < 0) {
            out->count = mark;
            return push(out, capacity, WORDPIECE_UNK, word_start, word_end);
        }
        if (push(out, capacity, (uint32_t)id, n->origins[first + start],
                 n->origins[first + start + matched - 1] + 1))
            return -1;
        start += matched;
    }
    return 0;
}

static int encode_plain(const WordPiece* t, const uint32_t* text, size_t start, size_t end,
                        WordPieceTokens* out, size_t* capacity) {
    Normalized n = {0};
    int rc = normalize(text, start, end, &n);
    for (size_t i = 0; rc == 0 && i < n.count;) {
        if (n.chars[i] == ' ') {
            i++;
        } else if (is_punctuation(n.chars[i])) {
            rc = encode_word(t, &n, i, i + 1, out, capacity);
            i++;
        } else {
            size_t j = i;
            while (j < n.count && n.chars[j] != ' ' && !is_punctuation(n.chars[j])) j++;
            rc = encode_word(t, &n, i, j, out, capacity);
            i = j;
        }
    }
    free(n.chars);
    free(n.origins);
    return rc;
}

#define SPECIAL(text, id) {text, sizeof(text) - 1, id}
static const struct {
    const char* text;
    size_t size;
    uint32_t id;
} SPECIALS[] = {SPECIAL("[PAD]", 0), SPECIAL("[UNK]", WORDPIECE_UNK), SPECIAL("[CLS]", WORDPIECE_CLS),
                SPECIAL("[SEP]", WORDPIECE_SEP), SPECIAL("[MASK]", 103)};

static int special_at(const uint32_t* text, size_t length, size_t at) {
    if (text[at] != '[') return -1;
    for (size_t s = 0; s < sizeof SPECIALS / sizeof *SPECIALS; s++) {
        size_t size = SPECIALS[s].size;
        if (at + size > length) continue;
        size_t k = 0;
        while (k < size && text[at + k] == (unsigned char)SPECIALS[s].text[k]) k++;
        if (k == size) return (int)s;
    }
    return -1;
}

int wordpiece_encode(const WordPiece* t, const uint32_t* text, size_t length, int add_specials,
                     WordPieceTokens* out) {
    memset(out, 0, sizeof *out);
    size_t capacity = 0;
    int rc = add_specials ? push(out, &capacity, WORDPIECE_CLS, 0, 0) : 0;
    size_t plain = 0;
    for (size_t i = 0; rc == 0 && i <= length; i++) {
        int special = i < length ? special_at(text, length, i) : -1;
        if (i < length && special < 0) continue;
        rc = encode_plain(t, text, plain, i, out, &capacity);
        if (rc == 0 && special >= 0) {
            size_t size = SPECIALS[special].size;
            rc = push(out, &capacity, SPECIALS[special].id, i, i + size);
            i += size - 1;
            plain = i + 1;
        }
    }
    if (rc == 0 && add_specials) rc = push(out, &capacity, WORDPIECE_SEP, 0, 0);
    if (rc) wordpiece_tokens_free(out);
    return rc;
}

void wordpiece_tokens_free(WordPieceTokens* tokens) {
    free(tokens->ids);
    free(tokens->starts);
    free(tokens->ends);
    memset(tokens, 0, sizeof *tokens);
}
