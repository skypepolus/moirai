#ifndef MOIRAI_MUSE_TOOLS_H
#define MOIRAI_MUSE_TOOLS_H

#include <stddef.h>

#include "coord.h"
#include "qwen_tools.h"

#define MUSE_MAX_MCP_CALLS 4
#define MUSE_MAX_CLIENT_CALLS 8

/* Parses Muse ATEM calls collected by QwenFrame's generic tool-message framing. */
int muse_parse_calls(const QwenFrame* frame, const ClientTool* tools, size_t ntools, size_t max_calls,
                     QwenCall calls[QWEN_MAX_CALLS], size_t* ncalls, char* error, size_t error_n);

#endif
