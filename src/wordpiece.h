#ifndef MOIRAI_WORDPIECE_H
#define MOIRAI_WORDPIECE_H

#include <stddef.h>
#include <stdint.h>

#include "buf.h"

/*
 * BERT uncased WordPiece tokenizer (clean text, split CJK, strip accents,
 * lowercase, split punctuation, longest-match WordPiece), with code-point
 * offsets into the input. It matches the Hugging Face fast tokenizer that
 * sentence-transformers/all-MiniLM-L6-v2 ships.
 */
typedef struct WordPiece WordPiece;

enum { WORDPIECE_UNK = 100, WORDPIECE_CLS = 101, WORDPIECE_SEP = 102, WORDPIECE_VOCAB = 30522 };

typedef struct {
    uint32_t* ids;
    size_t* starts;
    size_t* ends;
    size_t count;
} WordPieceTokens;

/* Loads a vocab.txt of exactly WORDPIECE_VOCAB lines. Returns NULL and fills err on failure. */
WordPiece* wordpiece_load(const char* vocab_path, char* err, size_t errlen);
void wordpiece_free(WordPiece* tokenizer);

/* add_specials wraps the ids in [CLS] ... [SEP]. Returns 0, or -1 when out of memory. */
int wordpiece_encode(const WordPiece* tokenizer, const uint32_t* text, size_t length,
                     int add_specials, WordPieceTokens* out);
void wordpiece_tokens_free(WordPieceTokens* tokens);

/* UTF-8 to code points. Returns -1 for malformed input. Free *out with free(). */
int utf8_decode(const char* text, size_t size, uint32_t** out, size_t* count);
/* Appends code points [start, end) as UTF-8. */
void utf8_put(Buf* out, const uint32_t* text, size_t start, size_t end);

#endif
