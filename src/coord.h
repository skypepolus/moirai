#ifndef MOIRAI_COORD_H
#define MOIRAI_COORD_H

#include <pthread.h>
#include <stddef.h>
#include <sys/types.h>
#include "buf.h"
#include "session_id.h"

typedef struct {
    char** v; /* argv prefix; --session-id and other arguments are appended */
    int n;
} Cmd;

typedef struct {
    char** selected_tools;
    size_t nselected;
    int max_rounds;
} MCPConfig;

typedef struct {
    char* name;
    size_t name_n;
    char* chat_template;
    char* template_style;
    char* default_system;
    int thinking;
    int reasoning_effort; /* the template has the reasoning-effort line (Qwen3.8 does, Qwen3.5 does not) */
    int preserve_thinking; /* the template keeps the reasoning of every earlier reply, not only the last turn's */
    int granite_42; /* exact Granite 4.2 reasoning and tool-call replay rules */
    int vision;
    Cmd create, backend, input, output, shutdown;
    MCPConfig mcp;
    int pressure_enabled;
    double pressure_estimated_seconds;
    double idle_seconds; /* "client_tool_idle_seconds" of pressure_suspend; 0 when not configured */
    int stop_on_tool_call; /* "client_tool_stop_on_call" of pressure_suspend */
    int stop_on_every_turn; /* "client_tool_stop_on_every_turn" of pressure_suspend */
    char* pressure_json;
    size_t pressure_json_n;
    char* history_json;
    size_t history_json_n;
    char* compaction_json;
    char* tokenizer_vocabulary;
    struct Compaction* compaction; /* parsed "compaction" settings; NULL when not configured */
    char* canonical_config;
    size_t canonical_config_n;
} Model;

typedef struct {
    char* role;
    char* content;
    size_t role_n;
    size_t content_n;
} ChatMessage;

typedef struct {
    char* name;
    char* schema_json;
    size_t name_n;
    size_t schema_n;
    int client_owned;
} ClientTool;

typedef struct Session Session;

typedef struct {
    Model* models;
    size_t nmodels;
    const char* root; /* session directory root, e.g. ~/.moirae/session */
    int ready_ms, reply_ms;
    int queue_limit, queue_wait_ms;
    const char* ownership_root;
    int managed;
    char managed_id[SESSION_ID_LEN + 1];
    char engine_id[64];
    char* managed_title;
    size_t managed_title_n;
    int conversation_fd;
    int owner_fd;
    int maintenance_busy;
    unsigned long generations, active, busy_rejections, queue_rejections, queue_timeouts;
    unsigned long disconnects_drained; /* replies whose client went away, which went on to the end */
    unsigned long queued;
    pthread_mutex_t admission;
    pthread_cond_t admission_cond;
    pthread_mutex_t lock;
    Session* cur;
    /* A managed conversation whose engine was stopped to free memory while it waited for the client's tool results:
     * the engine session to start again, and what the live one had settled. */
    struct {
        char engine[64];
        const Model* model;
        char* tools_key;
        int effort;
        int repaired;
        char call_id[64];
    } suspended;
    unsigned long idle_epoch; /* changes whenever a watcher for such a wait is to stop */
    long idle_due_ms;
    const Model* idle_model;
    int (*under_pressure)(void); /* what coord_watch_results was last given, to watch again after a refused request */
    /* The summary compaction last made for the managed conversation, and what it covers. */
    struct {
        char conversation[SESSION_ID_LEN + 1];
        size_t covers; /* canonical messages the summary stands for */
        char digest[65];
        char* summary;
        size_t summary_n;
        char engine[64]; /* the engine session seeded with it */
    } rolling;
    /* What a generation was given to tell its client how a compaction goes (coord_set_progress), and the compaction
     * under way. */
    void (*progress)(void* ctx, const char* fields, size_t n);
    void* progress_ctx;
    struct {
        int active;
        const char* mode; /* "session" or "runs" */
        int part, parts;
        long started_ms;
    } compacting;
} Coord;

/*
 * Lets `progress` hear how a compaction goes during the next coord_generate_admitted: it is given the JSON members
 * (without braces) of a `compaction_progress` event, which are published on the event stream in any case; see
 * note_progress in coord.c for the phases. Clear it (NULL) when the call returns.
 */
void coord_set_progress(Coord* c, void (*progress)(void* ctx, const char* fields, size_t n), void* ctx);

/* Called for each piece of the reply: text, or a control token name. */
/* is_control: 0 text, 1 control token, 2 warning text, 3 prefill/replay progress JSON members */
typedef void (*CoordEmit)(void* ctx, int is_control, const char* s, size_t n);
typedef int (*CoordReplyValidate)(void* ctx, int end, char* err, size_t errlen);

char* coord_client_tools_key(const Model* model, int managed,
                             const ClientTool* tools, size_t ntools);

/* A request's choices for a model with a switchable reasoning mode (capabilities "reasoning_control").
 * `thinking` is 0 or 1, `effort` an index into REASONING_EFFORTS; -1 leaves the template's own. */
typedef struct {
    int thinking;
    int effort;
} Reasoning;

#define REASONING_UNSET ((Reasoning){-1, -1})
/* QWEN3_5_EFFORT of moirai/chat_templates.py, in index order. */
#define REASONING_EFFORTS {"xhigh", "medium", "low"}
#define REASONING_EFFORT_COUNT 3

#define COORD_CONTEXT_EXCEEDED 5
#define COORD_INVALID_TOOL_OUTPUT 6

/* Sends the last of users[0..n) to a session of `model` (reusing the live one
 * when the earlier turns match) and streams the reply to emit.
 * Returns 0 and sets *end to 0x03 ETX, 0x17 ETB or 0x18 CAN; or -1 with a
 * message in err, or 4 with one when compaction cannot summarize the older
 * messages (a conflict, as in the Python gateway), or COORD_CONTEXT_EXCEEDED
 * when the engine refused the prompt because it does not fit. */
int coord_generate(Coord* c, const Model* model, ChatMessage* messages, size_t n,
                   ClientTool* tools, size_t ntools, Reasoning reasoning, CoordEmit emit,
                   void* ctx, int* end, char* err, size_t errlen);
int coord_admit(Coord* c, char* err, size_t errlen);
int coord_begin_maintenance(Coord* c, char* err, size_t errlen);
void coord_end_maintenance(Coord* c);
/* Adds the calls (the JSON of a "tool_calls" message) the last reply made to the live session's messages, where the
 * next request's history has them. */
void coord_note_calls(Coord* c, const char* json, size_t n);
/* The same for a reply of a Granite-H or RWKV-7 model that made one call, with `call_id` its ID: the words before the call
 * are not kept (the Python gateway does not keep them either). */
void coord_note_client_call(Coord* c, const char* json, size_t n, const char* call_id);

/* The prompt that gives an RWKV model a tool's output (RWKV has no tool-response tokens). */
void render_rwkv_tool_result(const char* output, size_t n, Buf* out);
/* The turn that gives a Qwen3.8 model the results of its tool calls (python: tool_response_segments), for the live
 * session whose last reply made them. */
void coord_render_qwen_tool_response(const Model* model, const char* const* texts, const size_t* lengths, size_t n,
                                     Reasoning reasoning, Buf* out);
void coord_render_muse_tool_response(const char* const* names, const size_t* name_lengths,
                                     const char* const* texts, const size_t* lengths, size_t n, Buf* out);
int coord_generate_admitted(Coord* c, const Model* model, ChatMessage* messages, size_t n,
                            ClientTool* tools, size_t ntools, Reasoning reasoning, int allow_compaction, CoordEmit emit,
                            void* ctx, CoordReplyValidate validate, int* end, char* err,
                            size_t errlen);
/* After a completed managed turn, summarizes and retires a session at its configured checkpoint.
 * Returns 1 when a replacement was started, 0 when no checkpoint was due or possible, and -1 on a
 * non-fatal checkpoint failure (the original session was retained or resumed). */
int coord_post_turn_compact(Coord* c, const Model* model, int allow_compaction,
                            ClientTool* tools, size_t ntools, CoordEmit emit, void* ctx,
                            char* err, size_t errlen);
/* Compacts the active managed conversation even before its automatic checkpoint.
 * Returns 1 when compacted, 0 when there is nothing eligible to summarize, or -1 with an error. */
int coord_force_compact(Coord* c, const char* session_id,
                        CoordEmit emit, void* ctx, char* err, size_t errlen);
int coord_tool_followup(Coord* c, const Model* model, const Buf* prompt,
                        const Buf* calls, const Buf* results, size_t nresults,
                        ClientTool* tools, size_t ntools, Reasoning reasoning, int allow_compaction,
                        CoordEmit emit, void* ctx, int* end, char* err, size_t errlen);
int coord_suspend(Coord* c, char* id, size_t id_len,
                  char* err, size_t errlen);
int coord_resume(Coord* c, const Model* model, const char* id,
                 const char* tools_key,
                 char* err, size_t errlen);
void coord_note_engine(Coord* c);
/* Whether the current engine session has consumed the canonical revision in its link. */
int coord_engine_seeded(Coord* c);
char* coord_current_tools_key(Coord* c);
/* Publishes the active managed session's actual token usage. Returns 1 when an event was sent. */
int coord_publish_context_usage(Coord* c, const Model* model);

/* Starts watching the conversation that just ended a reply with calls for the client's tools: when no request has come
 * for model->idle_seconds and `under_pressure` says memory is short, its engine is stopped (the next request starts it
 * again, in the same engine session). Checked again every model->idle_seconds while there is no pressure. */
void coord_watch_results(Coord* c, const Model* model, int (*under_pressure)(void));
/* Stops the active model after its client tool-call reply has been sent. 0 means off/already stopped/success. */
/* Stops a managed conversation's engine after a completed reply: after every
 * reply when the model stops on every turn, or after a client tool-call reply
 * when it stops on tool calls. Returns 0 when stopped or nothing to do, -1
 * when a tool-call stop was wanted but the reply was not waiting for results. */
int coord_stop_after_reply(Coord* c, const Model* model, const char* session_id,
                           int has_tool_call, char* err, size_t errlen);
/* Runs due idle-suspension work from the gateway's single-process event loop. */
void coord_idle_tick(Coord* c);

/* Stops the engine of the open conversation `session_id` at its client's request, while the client runs the tools its
 * last reply called (the next request starts it again). 0 on success (also when it is already suspended); -1 when the
 * conversation is not open here, -2 when a request is running, -3 when it is not waiting for tool results; err says why. */
int coord_suspend_waiting(Coord* c, const char* session_id, char* err, size_t errlen);

/* Returns 1 when the active model is ready, 0 when not loaded, -1 while busy, -2 when suspended. */
int coord_readiness(Coord* c, const char* model);
const char* coord_current_model(Coord* c);
const char* coord_current_engine(Coord* c);
const char* coord_managed_id(Coord* c);
/* Closes and removes the live session of an ordinary (transcript) request, if any; 1 when one was. A managed
 * conversation must not start on it: it would carry that request's history into the conversation. */
int coord_drop_ordinary(Coord* c);

/* Whether a wake-up of `conversation` can run now: 0, or 1 with why set. It cannot while a request runs, or while
 * another session (an ordinary one, or another conversation) is the gateway's. */
int coord_wake_ready(Coord* c, const char* conversation, char* why, size_t whylen);
int coord_set_managed(Coord* c, const char* session_id, int create);
int coord_release(Coord* c, const char* session_id);
int coord_set_title(Coord* c, const char* session_id, const char* title);
void coord_metrics_json(Coord* c, Buf* out);
void coord_note_disconnect_drained(Coord* c);

void coord_close(Coord* c);

/* Async-signal-safe. Waits for a session to start or reply give up promptly once set. */
void coord_request_stop(void);

#endif
