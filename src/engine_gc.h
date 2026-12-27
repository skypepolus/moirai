#ifndef MOIRAI_ENGINE_GC_H
#define MOIRAI_ENGINE_GC_H

#include <stddef.h>

#include "session_id.h"

/*
 * Collecting engine session directories. Moirae creates <root>/<ID>/ for every
 * session and never removes it, so the gateway removes the sessions it created
 * once nothing refers to them, and `moirai --gc-sessions` collects older ones.
 */

typedef struct {
    char (*ids)[SESSION_ID_LEN + 1];
    size_t n, cap;
} IdSet;

typedef enum {
    ENGINE_REMOVED,
    ENGINE_MISSING, /* there is no such directory */
    ENGINE_BUSY,    /* a backend or output frontend still holds the session */
    ENGINE_FAILED
} EngineRemoval;

/* True when MOIRAI_KEEP_ENGINE_SESSIONS is set, to inspect sessions after they end. */
int engine_keep_requested(void);
int id_is_session_id(const char* s, size_t n);
void idset_free(IdSet* set);
int idset_has(const IdSet* set, const char* id);

/*
 * Adds the engine sessions that the conversation record at path links to.
 * A missing file adds nothing and returns 0; an unreadable or invalid file
 * returns -1.
 */
int conversation_links(const char* path, IdSet* set);

/*
 * Removes <root>/<id> unless a backend holds its lock or a frontend still
 * answers on one of its sockets. The directory is renamed first, so an
 * interrupted removal leaves a ".moirai-gc-<id>" directory that a later sweep
 * finishes. Deciding that nothing refers to the session is the caller's job.
 */
EngineRemoval engine_session_remove(const char* root, const char* id);

typedef struct {
    const char* engine_root;
    const char* const* ownership_roots;
    size_t nroots;
    int remove;        /* 0 only reports */
    int min_age_days;  /* newer sessions are left alone, so one being created is safe */
} EngineSweep;

/* Prints a JSON report on stdout. Returns 0, or 1 when anything failed. */
int engine_sweep(const EngineSweep* sweep);

#endif
