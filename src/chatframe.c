#define _POSIX_C_SOURCE 200809L
#include "chatframe.h"

#include <errno.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void chatframe_init(ChatFrame* f, int fd, size_t limit) {
    memset(f, 0, sizeof *f);
    f->fd = fd;
    f->limit = limit;
}

cf_status chatframe_request(ChatFrame* f, const unsigned char* payload, size_t n) {
    if (!payload || n == 0 || n > f->limit) {
        errno = EMSGSIZE;
        return CF_FAILED;
    }
    f->out_total = n + 4;
    f->head[0] = (unsigned char)(n >> 24);
    f->head[1] = (unsigned char)(n >> 16);
    f->head[2] = (unsigned char)(n >> 8);
    f->head[3] = (unsigned char)n;
    f->out = payload;
    f->out_sent = 0;
    f->out_active = 1;
    return CF_DONE;
}

cf_status chatframe_write_step(ChatFrame* f) {
    if (!f->out_active) return CF_DONE;
    for (;;) {
        const unsigned char* at;
        size_t want;
        if (f->out_sent < 4) {
            at = f->head + f->out_sent;
            want = 4 - f->out_sent;
        } else {
            at = f->out + (f->out_sent - 4);
            want = f->out_total - f->out_sent;
        }
        ssize_t wrote = write(f->fd, at, want);
        if (wrote > 0) {
            f->out_sent += (size_t)wrote;
            if (f->out_sent == f->out_total) {
                f->out_active = 0;
                return CF_DONE;
            }
            continue;
        }
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return CF_AGAIN;
        return CF_FAILED; /* errno is what the socket said */
    }
}

cf_status chatframe_read_step(ChatFrame* f) {
    if (f->reply_ready) return CF_DONE;
    for (;;) {
        ssize_t got;
        if (f->head_n < 4) {
            got = read(f->fd, f->head + f->head_n, 4 - f->head_n);
        } else if (!f->body) {
            f->body_total = ((size_t)f->head[0] << 24) | ((size_t)f->head[1] << 16) |
                            ((size_t)f->head[2] << 8) | (size_t)f->head[3];
            if (f->body_total == 0 || f->body_total > f->limit) {
                errno = EMSGSIZE;
                return CF_FAILED;
            }
            f->body = malloc(f->body_total + 1);
            if (!f->body) return CF_FAILED; /* ENOMEM from malloc */
            f->body[f->body_total] = 0;
            continue;
        } else {
            got = read(f->fd, f->body + f->body_n, f->body_total - f->body_n);
        }
        if (got > 0) {
            if (f->head_n < 4) {
                f->head_n += (size_t)got;
            } else {
                f->body_n += (size_t)got;
                if (f->body_n == f->body_total) {
                    f->reply_ready = 1;
                    return CF_DONE;
                }
            }
            continue;
        }
        if (got == 0) {
            errno = ECONNRESET; /* the peer went away inside the frame */
            return CF_FAILED;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return CF_AGAIN;
        return CF_FAILED; /* errno is what the socket said */
    }
}

/* Runs `step` until it reports anything but CF_AGAIN, polling the fd in between.
 * On a ready fd with no usable event left (HUP or ERR), the exchange is over. */
static cf_status drive(ChatFrame* f, short want, cf_status (*step)(ChatFrame*)) {
    for (;;) {
        cf_status s = step(f);
        if (s != CF_AGAIN) return s;
        struct pollfd pfd = {f->fd, want, 0};
        int ready = poll(&pfd, 1, -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            return CF_FAILED; /* errno is what poll said */
        }
        if ((pfd.revents & want) == 0) {
            errno = ECONNRESET;
            return CF_FAILED;
        }
    }
}

cf_status chatframe_write(ChatFrame* f) {
    return drive(f, POLLOUT, chatframe_write_step);
}

cf_status chatframe_read(ChatFrame* f) {
    return drive(f, POLLIN, chatframe_read_step);
}

const unsigned char* chatframe_body(const ChatFrame* f, size_t* n) {
    if (n) *n = f->body_total;
    return f->reply_ready ? f->body : NULL;
}

void chatframe_reset(ChatFrame* f) {
    free(f->body);
    f->body = NULL;
    f->head_n = 0;
    f->body_total = 0;
    f->body_n = 0;
    f->reply_ready = 0;
    f->out = NULL;
    f->out_total = 0;
    f->out_sent = 0;
    f->out_active = 0;
}
