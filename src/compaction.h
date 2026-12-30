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
#include <stdint.h>

#include "buf.h"
#include "coord.h"
#include "json.h"

typedef struct Compaction {
    int context_tokens; /* 0: the context limit the engine wrote into the session's metadata */
    int reserve_tokens, recent_messages, summary_max_chars;
    int summary_chunk_chars; /* the conversation one summary request takes; summary_max_chars when not set */
    int managed_only;        /* compact managed conversations only; other requests are left as they are */
    int summary_in_session;  /* a live session that holds the conversation is asked to summarize it */
    double post_turn_fraction; /* 0 disables; otherwise checkpoint after a completed turn at this fraction */
    void* vocabulary; /* read-only mapping of the AOT vocabulary */
    size_t vocabulary_size;
    struct Retrieval* retrieval; /* the earlier messages that match the question; NULL when not configured */
} Compaction;

/* The visible notice that precedes a reply whose conversation was compacted. */
#define COMPACTION_WARNING_MESSAGE "conversation context compacted; canonical history remains unchanged"
#define COMPACTION_WARNING "\n[Memory warning: " COMPACTION_WARNING_MESSAGE "]\n"

/*
 * Checks the model's "compaction" object as the Python gateway does and maps the vocabulary at
 * `vocabulary_path`. `style` is the chat template's style. Returns 0, or -1 with a message.
 */
int compaction_parse(const JVal* object, const char* style, const char* vocabulary_path,
                     Compaction** out, char* err, size_t errlen);
void compaction_free(Compaction* compaction);

/* Tokens of a prompt framed by wire.h, counted as its frontend tokenizes it; -1 on failure. */
long compaction_wire_tokens(const Compaction* compaction, const char* wire, size_t n);

/*
 * Whether `tokens` exceeds context_tokens - reserve_tokens. `limit` is the engine's context limit (0 if unknown),
 * used when no context_tokens is configured; with neither, or a context too small to judge, nothing is needed.
 */
int compaction_needed(const Compaction* compaction, long tokens, unsigned limit);

/* Whether a completed engine turn has crossed the configured post-turn checkpoint. */
int compaction_post_turn_needed(const Compaction* compaction, uint64_t used, unsigned limit);

/* Whether a pending client-tool round leaves a quarter of the context for a later live summary. */
int compaction_pending_room(const Compaction* compaction, uint64_t used, unsigned limit, long incoming);

/*
 * The most characters one summary request takes of the conversation. It has to fit the engine's context with the
 * summary before it, counting a token for each character (compaction_chunk_chars in moirai/compaction.py).
 */
int compaction_chunk_chars(const Compaction* compaction, unsigned limit);

/* How many leading messages to summarize; 0 when none can be without losing the recent ones. */
size_t compaction_split(const Compaction* compaction, const ChatMessage* messages, size_t n);

/*
 * The request that asks a model to summarize messages[0..n), after the summary `prior` of what came
 * before it (NULL or empty for none). -1 when the messages are too large for one request.
 */
int compaction_summary_request(const Compaction* compaction, const ChatMessage* messages, size_t n,
                               const Buf* prior, int max_chars, Buf* out);

/*
 * Where the run of messages that starts at `from` and fits one summary request ends (exclusive), so
 * a long prefix is summarized in turns; 0 when messages[from..n) holds a message too large for one.
 */
size_t compaction_chunk_end(const Compaction* compaction, const ChatMessage* messages, size_t from, size_t n,
                            int max_chars);

/* Identifies messages[0..n) (64 hex digits), so a stored summary is used only for the history it covers. */
void compaction_digest(const ChatMessage* messages, size_t n, char out[65]);

/* The request that asks a live session, which holds the conversation, to summarize all of it. */
void compaction_live_summary_request(Buf* out);

/* The summary with surrounding whitespace removed. Returns -1 when empty and -2 when too large.
 * `characters_out` receives its trimmed Unicode character count in either case. */
int compaction_summary_text(const Compaction* compaction, const char* text, size_t n, int cut_off,
                            Buf* out, size_t* characters_out);

/* The system message that carries `summary` in place of the older messages. */
#define COMPACTION_SUMMARY_PREFIX "Earlier conversation summary (canonical history remains available):\n"
void compaction_summary_message(const Buf* summary, Buf* out);

/* Whether `message` is that system message; sets *text and *n to the summary it carries. */
int compaction_is_summary(const ChatMessage* message, const char** text, size_t* n);

#endif
