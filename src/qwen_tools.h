#ifndef MOIRAI_QWEN_TOOLS_H
#define MOIRAI_QWEN_TOOLS_H

#include <stddef.h>

#include "buf.h"
#include "coord.h"
#include "json.h"

/*
 * The calls of a Qwen3.8 reply, as python's mcp_orchestration.parse_qwen_calls and Coordinator._split_qwen_call read
 * them: each call is `<function=NAME>` with a `<parameter=KEY>` block for each argument, between the call markers.
 * The reply is fed in piece by piece; what comes before the first <tool_call> is the reply's own text.
 */

#define QWEN_MAX_MCP_CALLS 4
#define QWEN_MAX_CLIENT_CALLS 8
#define QWEN_MAX_CALLS QWEN_MAX_CLIENT_CALLS /* storage is large enough for the client-owned limit */
#define QWEN_MAX_CALL_BYTES 16384 /* the text of all of them */

typedef struct {
    int opened;       /* a <tool_call> came */
    int nonblank;     /* since the first one, something besides call markers and white space */
    int stray;        /* a </tool_call> came before any <tool_call> */
    int inside;       /* a call is open */
    int framing;      /* a marker or words stood where none may */
    size_t framing_at;/* how many calls had closed when that happened */
    Buf text;         /* the call being read */
    Buf bodies;       /* the calls closed so far, one after another */
    size_t lengths[QWEN_MAX_CALLS + 1];
    size_t closed;    /* calls closed (only the first QWEN_MAX_CALLS + 1 are kept) */
} QwenFrame;

typedef struct {
    char* name;
    size_t name_n;
    char* arguments; /* a JSON object */
    size_t arguments_n;
} QwenCall;

void qwen_frame_reset(QwenFrame* frame);
void qwen_frame_free(QwenFrame* frame);

/* Feeds a piece of the reply. Returns 0 for one that belongs to the reply's text (it comes before any call). */
int qwen_frame_piece(QwenFrame* frame, int is_control, const char* s, size_t n);

/* Whether the reply made a call: one that is only markers and white space (the model began one and stopped) is none. */
int qwen_frame_made_call(const QwenFrame* frame);

/* The calls, in order; `tools` say which names may be called and how their parameters are typed. On failure returns 0
 * with the reason in `error` (the same words as python's). */
int qwen_parse_calls(const QwenFrame* frame, const ClientTool* tools, size_t ntools, size_t max_calls,
                     QwenCall calls[QWEN_MAX_CALLS], size_t* ncalls, char* error, size_t error_n);
void qwen_calls_free(QwenCall* calls, size_t ncalls);

/* Converts one textual tool argument to a schema-typed JSON value. */
int tool_put_argument(Buf* out, const char* text, size_t n, const JVal* schema);

/* What the model is shown of a tool's result (python's qwen_result_text): `result` is the helper's {"result": ...}
 * answer. Returns 0 when the text is over `limit` bytes. */
int qwen_result_text(const char* helper_result, size_t helper_result_n, Buf* text, size_t limit);

#endif
