#ifndef MOIRAI_HISTORY_H
#define MOIRAI_HISTORY_H

#include <stddef.h>

#include "buf.h"
#include "json.h"

/*
 * Semantic search over one conversation's earlier messages, without Python.
 *
 * Messages are cut into overlapping token windows, embedded by Moirae's MiniLM
 * Metal process, and stored in a private SQLite index next to the canonical
 * conversation. The index is rebuilt or extended when the conversation or the
 * embedding runtime changes.
 */

/* Validates a model's history_memory object. Returns 0, or -1 with a message in err. */
int history_check_config(const JVal* config, char* err, size_t errlen);

/*
 * Updates the index for conversation_id under ownership_root, then writes the
 * search result for query to out as JSON. Returns 0, or -1 with a message in err.
 */
int history_search(const char* ownership_root, const char* conversation_id,
                   const JVal* config, const char* query, Buf* out, char* err, size_t errlen);

/* Reads and validates the canonical conversation `id` in `directory`: the parsed record (free it with json_free), or NULL
 * when it is missing, is not a private file of this user, or fails validation. */
JVal* history_read_conversation(const char* directory, const char* id);

/* Counters for tests: bytes read to hash files, and vocabularies built, since the process started. */
unsigned long long history_hashed_bytes(void);
unsigned long history_vocab_loads(void);

/* The best chunk of one message for a query: its message, cosine similarity and code point span. */
typedef struct {
    size_t position;
    double score;
    size_t start, end;
} SemanticHit;

/*
 * Compaction retrieval: embeds the sentence-sized chunks of texts[0..count) (UTF-8 of sizes[i] bytes) and
 * scores them against query, in memory, with a MiniLM process that is started and stopped here. On success
 * *hits holds one entry for each message that has a chunk, best score first (the lower position wins a
 * tie); the caller frees it. Returns 0, or -1 with a message in err.
 */
int history_semantic(const char* model_dir, const char* native_bin, const char* native_weights,
                     const char* const* texts, const size_t* sizes, size_t count, const char* query,
                     size_t query_size, SemanticHit** hits, size_t* nhits, char* err, size_t errlen);

#endif
