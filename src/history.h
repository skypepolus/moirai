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

/* Counters for tests: bytes read to hash files, and vocabularies built, since the process started. */
unsigned long long history_hashed_bytes(void);
unsigned long history_vocab_loads(void);

#endif
