/* The JSON parser and writers: no crash, and a value's own output must parse back to the same value. */
#include <stdlib.h>
#include <string.h>

#include "../../src/buf.h"
#include "../../src/json.h"
#include "fuzz.h"

const FuzzSeed FUZZ_SEEDS[] = {
    FUZZ_SEED("{\"a\":[1,2.5,-3e2,true,false,null],\"b\":{\"c\":\"d\\n\\u00e9\\ud83d\\ude00\"}}"),
    FUZZ_SEED("[\"\\u0000\",\"\\\"\",\"\\\\\",\"\\/\",\"\\b\\f\\n\\r\\t\"]"),
    FUZZ_SEED("{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}"),
    FUZZ_SEED("  [ ]  "),
    FUZZ_SEED("{\"k\":1,\"k\":2}"),
    FUZZ_SEED("123456789012345678901234567890"),
    /* A number too large for a double used to parse to infinity, which the writers spell "inf". */
    FUZZ_SEED("123456789012345678901234567891e9990"),
    FUZZ_SEED("[1e400,-1e400,1e-400,01,.5,1.,+1,-,1e,-0,1E+2]"),
    FUZZ_SEED("\"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80\""),
    FUZZ_SEED_END,
};

static void require(int condition) {
    if (!condition) abort();
}

static void canonical(const JVal *value, Buf *out) { json_put_canonical(out, value); }

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    JVal *value = json_parse((const char *)data, size);
    if (!value) return 0;
    Buf plain = {0}, spaced = {0}, sorted = {0}, first = {0}, second = {0};
    json_put_value(&plain, value);
    json_put_value_spaced(&spaced, value);
    json_put_value_sorted_spaced(&sorted, value);
    canonical(value, &first);

    if (value->type == J_OBJ) {
        for (size_t index = 0; index < value->count; ++index) {
            const JVal *found = json_get(value, value->keys[index]);
            require(found != NULL);
        }
    }
    (void)json_str(value);

    /* What the writers produce must be valid JSON that means the same thing. */
    JVal *again = json_parse(plain.p ? plain.p : "", plain.n);
    require(again != NULL);
    canonical(again, &second);
    require(first.n == second.n && (first.n == 0 || memcmp(first.p, second.p, first.n) == 0));
    JVal *respaced = json_parse(spaced.p ? spaced.p : "", spaced.n);
    require(respaced != NULL);
    JVal *resorted = json_parse(sorted.p ? sorted.p : "", sorted.n);
    require(resorted != NULL);

    json_free(resorted);
    json_free(respaced);
    json_free(again);
    json_free(value);
    buf_free(&plain);
    buf_free(&spaced);
    buf_free(&sorted);
    buf_free(&first);
    buf_free(&second);
    return 0;
}
