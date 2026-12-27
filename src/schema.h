#ifndef MOIRAI_SCHEMA_H
#define MOIRAI_SCHEMA_H

#include <stddef.h>

#include "json.h"

/*
 * Validates an instance against a JSON Schema (2020-12 vocabulary, plus the
 * draft-07 spellings of $defs/definitions). Keywords that constrain a value
 * but are not implemented make the schema unusable rather than being ignored,
 * so an unsupported schema can never silently accept bad arguments.
 *
 * Returns 0 when the instance is valid, -1 when it is not, and -2 when the
 * schema itself is invalid or uses an unsupported constraint. *err receives a
 * short description.
 */
int schema_validate(const JVal* schema, const JVal* instance, char* err, size_t errlen);

#endif
