#ifndef MOIRAI_REGISTRY_H
#define MOIRAI_REGISTRY_H

#define REPLY_IDLE_SECONDS 10

/*
 * The install layout of every model Moirae serves. Mirrors
 * moirai/model_registry.py, and tests/test_registry_parity.py keeps the two
 * identical.
 */

/* Prints every model and precision with its missing files. Returns 0. */
int registry_list(const char* prefix);

/* Prints a gateway configuration for the installed models. Returns 1 if none. */
int registry_discover(const char* prefix);

#endif
