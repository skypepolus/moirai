/*
 * The schema validator. The input is a schema, a NUL byte, then an instance (without a NUL byte, the
 * halves are the first and second half of the input). Any schema may be refused; none may crash it.
 */
#include <stdlib.h>
#include <string.h>

#include "../../src/json.h"
#include "../../src/schema.h"
#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}\0"
                "{\"path\":\"README.md\"}"),
    FUZZ_SEED("{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":10},"
                "\"mode\":{\"enum\":[\"a\",\"b\"]}},\"additionalProperties\":false}\0{\"n\":3,\"mode\":\"a\"}"),
    FUZZ_SEED("{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"minItems\":1}\0[1,2,3]"),
    FUZZ_SEED("{\"$defs\":{\"x\":{\"type\":\"string\",\"pattern\":\"^a\"}},\"$ref\":\"#/$defs/x\"}\0\"abc\""),
    FUZZ_SEED("{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}]}\0null"),
    FUZZ_SEED("{\"oneOf\":[{\"type\":\"integer\"},{\"type\":\"number\",\"multipleOf\":0.5}]}\0 2.5"),
    FUZZ_SEED("{\"$ref\":\"#\"}\0{}"),
    FUZZ_SEED_END,
};

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    const uint8_t *separator = memchr(data, 0, size);
    size_t schema_size = separator ? (size_t)(separator - data) : size / 2;
    size_t instance_at = separator ? schema_size + 1 : schema_size;
    JVal *schema = json_parse((const char *)data, schema_size);
    JVal *instance = json_parse((const char *)data + instance_at, size - instance_at);
    if (schema && instance) {
        char err[256];
        (void)schema_validate(schema, instance, err, sizeof err);
        /* Validating the schema against itself exercises other keywords on other values. */
        (void)schema_validate(schema, schema, err, sizeof err);
    }
    json_free(schema);
    json_free(instance);
    return 0;
}
