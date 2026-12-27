#ifndef MOIRAI_CONVERSATIONS_H
#define MOIRAI_CONVERSATIONS_H

#include <stddef.h>

#include "buf.h"

/*
 * The conversations the gateway owns, as JSON for a client that cannot read its files (moirai/conversation_api.py is
 * the Python gateway's twin and the reference for what is served):
 *
 *   GET /v1/moirai/conversations[?limit=N]   {"conversations": [{id, title, model, messages, modified, status, active}]}
 *   GET /v1/moirai/conversations/<ID>        {id, title, model, status, active, modified, messages: [{role, content}]}
 */

#define CONVERSATIONS_DEFAULT_LIMIT 50
#define CONVERSATIONS_MAX_LIMIT 500

/* The `limit` of a request (the text after "limit=", NULL for none): 1 to CONVERSATIONS_MAX_LIMIT, else the default. */
size_t conversations_limit(const char* text);

/* Writes the newest `limit` conversations of `ownership_root` to `out`; `active` is the ID this gateway has open or NULL. */
void conversations_list(const char* ownership_root, size_t limit, const char* active, Buf* out);

/* Writes one conversation to `out`: 1, or 0 when `id` names none that can be read (nothing is written). */
int conversations_get(const char* ownership_root, const char* id, const char* active, Buf* out);

#endif
