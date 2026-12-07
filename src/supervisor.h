#ifndef MOIRAI_SUPERVISOR_H
#define MOIRAI_SUPERVISOR_H

#include <stdint.h>

int gateway_supervise(const char* executable, const char* config, const char* public_socket,
                      uint32_t queue_limit, uint32_t queue_wait_ms);

#endif
