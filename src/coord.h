#ifndef MOIRAI_COORD_H
#define MOIRAI_COORD_H

#include <pthread.h>
#include <stddef.h>
#include <sys/types.h>

typedef struct {
    char** v; /* argv prefix; --session-id and other arguments are appended */
    int n;
} Cmd;

typedef struct {
    char* name;
    Cmd create, backend, input, output, shutdown;
} Model;

typedef struct Session Session;

typedef struct {
    Model* models;
    size_t nmodels;
    const char* root; /* session directory root, e.g. ~/.moirae/session */
    int ready_ms, reply_ms;
    pthread_mutex_t lock;
    Session* cur;
} Coord;

/* Called for each piece of the reply: text, or a control token name. */
typedef void (*CoordEmit)(void* ctx, int is_control, const char* s, size_t n);

/* Sends the last of users[0..n) to a session of `model` (reusing the live one
 * when the earlier turns match) and streams the reply to emit.
 * Returns 0 and sets *end to 0x03 ETX, 0x17 ETB or 0x18 CAN; or -1 with a
 * message in err. */
int coord_generate(Coord* c, const Model* model, char** users, size_t n, CoordEmit emit,
                   void* ctx, int* end, char* err, size_t errlen);

void coord_close(Coord* c);

#endif
