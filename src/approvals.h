#ifndef MOIRAI_APPROVALS_H
#define MOIRAI_APPROVALS_H

#include <stddef.h>

#include "buf.h"
#include "json.h"

/* Approvals a client that runs the model's tools asks the gateway to relay (moirai/approvals.py is the same thing in the
 * Python gateway; tests/test_approvals.py runs both). The questions and answers live in memory only.
 *
 * Each function returns 0 with the JSON to send in *out, or an HTTP status with the reason in err (409 also fills *out
 * with the approval, as the answer's "approval"). */
int approvals_request(const JVal* body, Buf* out, char* err, size_t errlen);
void approvals_list(Buf* out);
/* The approval once it is answered, or after `wait` seconds (at most 30). */
int approvals_get(const char* id, double wait, Buf* out, char* err, size_t errlen);
/* decision: approve, deny, suspend or withdraw. */
int approvals_decide(const char* id, const char* decision, const char* by, Buf* out, char* err, size_t errlen);

#endif
