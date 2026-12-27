#ifndef MOIRAI_RETRIEVAL_H
#define MOIRAI_RETRIEVAL_H

/*
 * Retrieval for compaction, as moirai/retrieval.py does it: a summary loses details, so the earlier
 * messages that bear on the latest question are found by meaning (MiniLM over sentence-sized chunks),
 * by words (BM25) or both, and offered as they were said next to the summary.
 */

#include <stddef.h>

#include "buf.h"
#include "coord.h"
#include "json.h"

typedef struct Retrieval {
    int mode; /* RETRIEVAL_LEXICAL, RETRIEVAL_SEMANTIC or RETRIEVAL_HYBRID */
    int limit, per_turn;
    double min_score;
    char *model_dir, *native_bin, *native_weights;
} Retrieval;

enum { RETRIEVAL_LEXICAL, RETRIEVAL_SEMANTIC, RETRIEVAL_HYBRID };

/* The longest question that is searched, in characters; the rest is cut. */
#define RETRIEVAL_QUERY_CHARS 400

/* Checks a compaction "retrieval" object as the Python gateway does. Returns 0, or -1 with a message. */
int retrieval_parse(const JVal* object, Retrieval** out, char* err, size_t errlen);
void retrieval_free(Retrieval* retrieval);

/*
 * Writes to out the block of the earlier messages that bear on `question`, found among messages[0..n)
 * (system messages are not searched), for a prompt about `subject` ("the latest question"); nothing is
 * written when none match. Returns 0, or -1 with a message in err (the caller goes on without excerpts).
 */
int retrieval_excerpts(const Retrieval* retrieval, const ChatMessage* messages, size_t n, const char* question,
                       size_t question_n, const char* subject, Buf* out, char* err, size_t errlen);

#endif
