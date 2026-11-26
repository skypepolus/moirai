/*
 * Test driver: searches several conversations at once, one thread each, so the
 * shared hash cache and vocabulary are used concurrently as in the gateway.
 * usage: history_threads ROOT CONFIG_JSON ROUNDS CONVERSATION_ID...
 * Prints "RESULT <searches that succeeded> <searches that failed>".
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/history.h"

typedef struct {
    const char* root;
    const char* id;
    const JVal* config;
    int rounds;
    int ok, failed;
} Job;

static void* work(void* arg) {
    Job* job = arg;
    for (int i = 0; i < job->rounds; i++) {
        Buf out = {0};
        char err[512];
        if (history_search(job->root, job->id, job->config, "where is the router password", &out, err,
                           sizeof err) == 0 && out.n)
            job->ok++;
        else {
            job->failed++;
            fprintf(stderr, "%s: %s\n", job->id, err);
        }
        buf_free(&out);
    }
    return NULL;
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    JVal* config = json_parse(argv[2], strlen(argv[2]));
    int rounds = atoi(argv[3]);
    int count = argc - 4;
    Job* jobs = calloc((size_t)count, sizeof *jobs);
    pthread_t* threads = calloc((size_t)count, sizeof *threads);
    for (int i = 0; i < count; i++) {
        jobs[i] = (Job){argv[1], argv[4 + i], config, rounds, 0, 0};
        pthread_create(&threads[i], NULL, work, &jobs[i]);
    }
    int ok = 0, failed = 0;
    for (int i = 0; i < count; i++) {
        pthread_join(threads[i], NULL);
        ok += jobs[i].ok;
        failed += jobs[i].failed;
    }
    printf("RESULT %d %d\n", ok, failed);
    json_free(config);
    return failed ? 1 : 0;
}
