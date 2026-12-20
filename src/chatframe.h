#ifndef MOIRAI_CHATFRAME_H
#define MOIRAI_CHATFRAME_H

#include <stddef.h>

/* One length-prefixed frame over a stream socket, driven without blocking the caller.
 *
 * A frame is a 4-byte big-endian length followed by that many bytes, as in the native
 * protocol. `ChatFrame` holds both halves of one exchange: the request that has not
 * been written yet and the reply that has not been read yet. The reply body is
 * NUL-terminated, so it may go straight to `json_parse`.
 *
 * The step functions make one pass of progress and report it:
 *   CF_DONE    the phase is complete
 *   CF_AGAIN   the fd wants attention; poll it, then call the step again
 *   CF_FAILED  a hard error (the peer went away, the frame is out of range); errno is set
 * They assume the fd is `O_NONBLOCK`. `chatframe_write` and `chatframe_read` do the
 * polling for you and work on a blocking fd too, so an existing blocking call site
 * can adopt them with no change of behavior.
 */
typedef enum {
    CF_DONE = 0,
    CF_AGAIN = 1,
    CF_FAILED = 2
} cf_status;

typedef struct {
    int fd;
    size_t limit;
    unsigned char head[4];
    size_t head_n;
    unsigned char* body;
    size_t body_total;
    size_t body_n;
    int reply_ready;
    const unsigned char* out;
    size_t out_total;
    size_t out_sent;
    int out_active;
} ChatFrame;

void chatframe_init(ChatFrame* f, int fd, size_t limit);
/* Stages the request. Refuses an empty or oversized payload (CF_FAILED, errno EMSGSIZE)
 * before touching the fd. `payload` is borrowed and must stay valid until the write
 * is done. */
cf_status chatframe_request(ChatFrame* f, const unsigned char* payload, size_t n);
cf_status chatframe_write_step(ChatFrame* f);
cf_status chatframe_read_step(ChatFrame* f);
/* Writes the staged request, then (separately) reads one complete reply frame,
 * polling the fd as long as needed. Both return CF_DONE or CF_FAILED, never CF_AGAIN. */
cf_status chatframe_write(ChatFrame* f);
cf_status chatframe_read(ChatFrame* f);
/* The completed reply body, or NULL until `chatframe_read`(_step) said CF_DONE. */
const unsigned char* chatframe_body(const ChatFrame* f, size_t* n);
/* Frees the reply and clears both halves, so the same fd can carry another frame. */
void chatframe_reset(ChatFrame* f);

#endif
