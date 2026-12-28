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
    size_t message_count;
    int pending_preserved;
} ConversationFork;

/*
 * Forks a stopped, clean conversation. Durable engine state is cloned on a
 * supporting APFS volume when `source_engine_id` is the exact current link;
 * otherwise a replay-only child is published. `template_style` and `granite_42`
 * identify the model-specific checkpoint format. Returns 0 or -1 with why.
 */
int conversation_fork(
    const char* ownership_root, const char* engine_root,
    const char* source_id, const char* source_engine_id,
    const char* template_style, int granite_42,
    ConversationFork* result, char* why, size_t why_size);

void conversation_fork_json(const ConversationFork* result, Buf* out);

#endif
