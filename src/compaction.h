#ifndef MOIRAI_COMPACTION_H
#define MOIRAI_COMPACTION_H

/*
 * Conversation compaction for the C gateway. It follows moirai/compaction.py: when the
 * rendered conversation outgrows a token budget, the older messages are summarized and a fresh
 * engine session is seeded with the summary and the recent messages, while the canonical
 * conversation stays whole.
 *
 * Tokens are counted with the model's AOT vocabulary, the tokenizer its input frontend uses,
 * so the estimate is the length of the prompt the engine would receive.
 */

#include <stddef.h>

#include "buf.h"
#include "coord.h"
#include "json.h"

typedef struct Compaction {
    int context_tokens, reserve_tokens, recent_messages, summary_max_chars;
    void* vocabulary; /* read-only mapping of the AOT vocabulary */
    size_t vocabulary_size;
} Compaction;

/* The visible notice that precedes a reply whose conversation was compacted. */
#define COMPACTION_WARNING \
    "\n[Memory warning: conversation context compacted; canonical history remains unchanged]\n"

/*
 * Checks the model's "compaction" object as the Python gateway does and maps the vocabulary at
 * `vocabulary_path`. `style` is the chat template's style. Returns 0, or -1 with a message.
 */
int compaction_parse(const JVal* object, const char* style, const char* vocabulary_path,
                     Compaction** out, char* err, size_t errlen);
void compaction_free(Compaction* compaction);

/* Tokens of a prompt framed by wire.h, counted as its frontend tokenizes it; -1 on failure. */
long compaction_wire_tokens(const Compaction* compaction, const char* wire, size_t n);

/* Whether `tokens` exceeds context_tokens - reserve_tokens. */
int compaction_needed(const Compaction* compaction, long tokens);

/* How many leading messages to summarize; 0 when none can be without losing the recent ones. */
size_t compaction_split(const Compaction* compaction, const ChatMessage* messages, size_t n);

/* The request that asks a model to summarize messages[0..n). -1 when they are too large. */
int compaction_summary_request(const Compaction* compaction, const ChatMessage* messages, size_t n,
                               Buf* out);

/* The summary with surrounding whitespace removed, or -1 when it is empty or too large. */
int compaction_summary_text(const Compaction* compaction, const char* text, size_t n, Buf* out);

/* The system message that carries `summary` in place of the older messages. */
void compaction_summary_message(const Buf* summary, Buf* out);

#endif
