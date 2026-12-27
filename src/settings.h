#ifndef MOIRAI_SETTINGS_H
#define MOIRAI_SETTINGS_H

#include <stddef.h>

#include "buf.h"
#include "json.h"

/* Settings the ananke dashboard passes in the environment; moirai/settings.py reads the same ones the same way.
 *
 * MOIRAI_DEFAULT_SYSTEM_FILE names a UTF-8 text file (at most SETTINGS_MAX_SYSTEM bytes) whose trimmed content opens
 * every new managed conversation that has no system message. MOIRAI_BUILTIN_MCP lists, comma-separated, the built-in
 * MCP servers (clock, timers, reflection) that are on; the others are off. Unset leaves the configuration alone. */
#define SETTINGS_MAX_SYSTEM (64 * 1024)

/* The trimmed default system prompt as a malloc'd string (length in *n), or NULL when there is none or it cannot be
 * used (the reason is reported on stderr). Read on every call, so an edit applies to the next conversation. */
char* settings_default_system(size_t* n);

/* The directory of $MOIRAI_PATH (or ~/.moirai) as a malloc'd string; NULL with err set when the variable is not absolute. */
char* settings_moirai_root(char* err, size_t errlen);

/* Applies MOIRAI_BUILTIN_MCP to a configuration's text. Returns 0 when it is unset or the text is not a gateway
 * configuration (*out untouched), 1 with the new text in *out, or -1 with the reason in err. `catalog` is the chat
 * template catalog, which says which models can orchestrate MCP tools. */
int settings_apply_builtin_mcp(const JVal* catalog, const char* text, size_t n, Buf* out, char* err, size_t errlen);

#endif
