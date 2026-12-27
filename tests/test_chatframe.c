#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "../src/chatframe.h"

static void nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    assert(flags >= 0);
    assert(fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0);
}

static void read_exact(int fd, void* out, size_t n) {
    unsigned char* at = out;
    while (n) {
        ssize_t got = read(fd, at, n);
        if (got > 0) {
            at += got;
            n -= (size_t)got;
            continue;
        }
        if (got < 0 && errno == EINTR) continue;
        assert(0);
    }
}

static void rejects_invalid_requests(void) {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    ChatFrame frame;
    chatframe_init(&frame, pair[0], 4);
    assert(chatframe_request(&frame, NULL, 1) == CF_FAILED);
    assert(errno == EMSGSIZE);
    assert(chatframe_request(&frame, (const unsigned char*)"", 0) == CF_FAILED);
    assert(errno == EMSGSIZE);
    assert(chatframe_request(&frame, (const unsigned char*)"large", 5) == CF_FAILED);
    assert(errno == EMSGSIZE);
    close(pair[0]);
    close(pair[1]);
}

static void completes_a_request(void) {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    const unsigned char payload[] = "hello";
    ChatFrame frame;
    chatframe_init(&frame, pair[0], 1024);
    assert(chatframe_request(&frame, payload, sizeof payload - 1) == CF_DONE);
    assert(chatframe_write(&frame) == CF_DONE);
    unsigned char wire[4 + sizeof payload - 1];
    read_exact(pair[1], wire, sizeof wire);
    uint32_t encoded;
    memcpy(&encoded, wire, sizeof encoded);
    assert(ntohl(encoded) == sizeof payload - 1);
    assert(memcmp(wire + 4, payload, sizeof payload - 1) == 0);
    chatframe_reset(&frame);
    close(pair[0]);
    close(pair[1]);
}

static void preserves_a_partial_header_write(void) {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    const unsigned char payload[] = "12345678";
    ChatFrame frame;
    chatframe_init(&frame, pair[0], 1024);
    assert(chatframe_request(&frame, payload, sizeof payload - 1) == CF_DONE);

    /* Reproduce a nonblocking write that accepted only byte zero of the header. */
    assert(write(pair[0], frame.head, 1) == 1);
    frame.out_sent = 1;
    assert(chatframe_write_step(&frame) == CF_DONE);

    unsigned char wire[4 + sizeof payload - 1];
    read_exact(pair[1], wire, sizeof wire);
    uint32_t encoded;
    memcpy(&encoded, wire, sizeof encoded);
    assert(ntohl(encoded) == sizeof payload - 1);
    assert(memcmp(wire + 4, payload, sizeof payload - 1) == 0);
    chatframe_reset(&frame);
    close(pair[0]);
    close(pair[1]);
}

static void reads_a_fragmented_reply(void) {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    nonblocking(pair[0]);
    ChatFrame frame;
    chatframe_init(&frame, pair[0], 1024);
    const unsigned char payload[] = "hello";
    unsigned char wire[4 + sizeof payload - 1];
    uint32_t encoded = htonl(sizeof payload - 1);
    memcpy(wire, &encoded, sizeof encoded);
    memcpy(wire + 4, payload, sizeof payload - 1);

    assert(chatframe_read_step(&frame) == CF_AGAIN);
    for (size_t i = 0; i < sizeof wire; i++) {
        assert(write(pair[1], wire + i, 1) == 1);
        assert(chatframe_read_step(&frame) ==
               (i + 1 == sizeof wire ? CF_DONE : CF_AGAIN));
    }
    size_t n = 0;
    const unsigned char* body = chatframe_body(&frame, &n);
    assert(body && n == sizeof payload - 1);
    assert(memcmp(body, payload, n) == 0);
    assert(body[n] == 0);
    chatframe_reset(&frame);
    close(pair[0]);
    close(pair[1]);
}

static void refuses_an_oversized_reply(void) {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    nonblocking(pair[0]);
    ChatFrame frame;
    chatframe_init(&frame, pair[0], 4);
    uint32_t encoded = htonl(5);
    assert(write(pair[1], &encoded, sizeof encoded) == sizeof encoded);
    assert(chatframe_read_step(&frame) == CF_FAILED);
    assert(errno == EMSGSIZE);
    chatframe_reset(&frame);
    close(pair[0]);
    close(pair[1]);
}

int main(void) {
    rejects_invalid_requests();
    completes_a_request();
    preserves_a_partial_header_write();
    reads_a_fragmented_reply();
    refuses_an_oversized_reply();
    puts("chatframe ok");
    return 0;
}
