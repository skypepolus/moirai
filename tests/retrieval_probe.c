/*
 * Reads {"retrieval": {the compaction.retrieval options}, "question", "messages": [{"role", "content"}]} from
 * stdin and writes the block of earlier messages that src/retrieval.c offers for the question.
 * tests/e2e_retrieval_parity.py compares it with moirai/retrieval.py on a real MiniLM.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/json.h"
#include "../src/retrieval.h"

int main(void) {
    Buf input = {0};
    char block[8192];
    size_t n;
    while ((n = fread(block, 1, sizeof block, stdin)) > 0) buf_put(&input, block, n);
    JVal* root = json_parse(input.p, input.n);
    if (!root) {
        fprintf(stderr, "probe: input is not JSON\n");
        return 2;
    }
    Retrieval* retrieval = NULL;
    char err[512];
    JVal* options = (JVal*)json_get(root, "retrieval");
    if (!options || retrieval_parse(options, &retrieval, err, sizeof err)) {
        fprintf(stderr, "probe: %s\n", options ? err : "no retrieval options");
        return 2;
    }
    const JVal* list = json_get(root, "messages");
    ChatMessage* messages = calloc(list->count, sizeof *messages);
    for (size_t i = 0; i < list->count; i++) {
        const JVal* role = json_get(list->items[i], "role");
        const JVal* content = json_get(list->items[i], "content");
        messages[i] = (ChatMessage){role->str, content->str, role->len, content->len};
    }
    const JVal* question = json_get(root, "question");
    Buf out = {0};
    if (retrieval_excerpts(retrieval, messages, list->count, question->str, question->len,
                           "the latest question", &out, err, sizeof err)) {
        fprintf(stderr, "probe: %s\n", err);
        return 1;
    }
    fwrite(out.p ? out.p : "", 1, out.n, stdout);
    return 0;
}
