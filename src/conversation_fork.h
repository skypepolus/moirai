#ifndef MOIRAI_CONVERSATION_FORK_H
#define MOIRAI_CONVERSATION_FORK_H

#include <stddef.h>

#include "buf.h"

typedef struct {
    char source_id[17];
    char conversation_id[17];
    char engine_id[17];
    char mode[16];
    char state_kind[16];
    char fallback[512];
    char index_fallback[512];
    size_t message_count;
    int pending_preserved;
    int history_index_cloned;
    int vector_index_cloned;
} ConversationFork;

/* Finds the newest exact link for a clean conversation record. Empty model
 * and engine values mean the record has no resumable engine link. */
int conversation_fork_source(
    const char* ownership_root, const char* source_id,
    char* model, size_t model_size,
    char* engine_id, size_t engine_size,
    char* why, size_t why_size);

/*
 * Forks a stopped, clean conversation. Durable engine state is cloned on a
 * supporting APFS volume when `source_engine_id` is the exact current link;
 * otherwise a replay-only child is published. Valid SQLite recall indexes are
 * cloned and re-keyed independently; index failure never changes the fork
 * mode. `template_style` and `granite_42` identify the model-specific
 * checkpoint format. Returns 0 or -1 with why.
 */
int conversation_fork(
    const char* ownership_root, const char* engine_root,
    const char* source_id, const char* source_engine_id,
    const char* template_style, int granite_42,
    ConversationFork* result, char* why, size_t why_size);

void conversation_fork_json(const ConversationFork* result, Buf* out);

#endif
