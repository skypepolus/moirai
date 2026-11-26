/* Test driver: history_search ROOT CONVERSATION_ID CONFIG_JSON QUERY */
#include <stdio.h>
#include <string.h>

#include "../src/history.h"

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    JVal* config = json_parse(argv[3], strlen(argv[3]));
    Buf out = {0};
    char err[512];
    int rc = history_search(argv[1], argv[2], config, argv[4], &out, err, sizeof err);
    if (rc) fprintf(stderr, "%s\n", err);
    else puts(out.p);
    buf_free(&out);
    json_free(config);
    return rc ? 1 : 0;
}
