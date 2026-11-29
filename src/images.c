#include "images.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char name[PICTURE_NAME_N + 1];
    uint8_t* data;
    size_t size;
    unsigned long used; /* the store's clock when the picture was last added or staged */
} Stored;

static pthread_mutex_t store_lock = PTHREAD_MUTEX_INITIALIZER;
static Stored* store;
static size_t store_count, store_capacity, store_bytes;
static unsigned long store_clock;

static int is_open(const char* s, size_t left) { return left >= 3 && !memcmp(s, PICTURE_OPEN, 3); }
static int is_close(const char* s, size_t left) { return left >= 3 && !memcmp(s, PICTURE_CLOSE, 3); }

void picture_clean(Buf* out, const char* text, size_t n) {
    size_t from = 0;
    for (size_t i = 0; i < n;) {
        if (is_open(text + i, n - i) || is_close(text + i, n - i)) {
            buf_put(out, text + from, i - from);
            i += 3;
            from = i;
        } else {
            i++;
        }
    }
    buf_put(out, text + from, n - from);
}

static int base64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

/* base64.b64decode(payload, validate=True): only the alphabet, padding of at most two at the end. */
static uint8_t* base64_decode(const char* s, size_t n, size_t* size) {
    if (n % 4) return NULL;
    size_t padding = n >= 1 && s[n - 1] == '=' ? (n >= 2 && s[n - 2] == '=' ? 2 : 1) : 0;
    uint8_t* out = malloc(n / 4 * 3 + 1);
    if (!out) return NULL;
    size_t used = 0;
    for (size_t i = 0; i < n; i += 4) {
        int v[4];
        size_t real = (i + 4 == n) ? 4 - padding : 4;
        for (size_t k = 0; k < 4; k++) {
            v[k] = k < real ? base64_value((unsigned char)s[i + k]) : 0;
            if (k < real && v[k] < 0) {
                free(out);
                return NULL;
            }
        }
        if (real < 2) {
            free(out);
            return NULL;
        }
        out[used++] = (uint8_t)(v[0] << 2 | v[1] >> 4);
        if (real > 2) out[used++] = (uint8_t)((v[1] & 15) << 4 | v[2] >> 2);
        if (real > 3) out[used++] = (uint8_t)((v[2] & 3) << 6 | v[3]);
    }
    *size = used;
    return out;
}

/* The picture format the bytes start like (images.kind), or 0. */
static int picture_kind(const uint8_t* d, size_t n) {
    if (n >= 8 && !memcmp(d, "\x89PNG\r\n\x1a\n", 8)) return 1;
    if (n >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) return 1;
    if (n >= 6 && (!memcmp(d, "GIF87a", 6) || !memcmp(d, "GIF89a", 6))) return 1;
    if (n >= 12 && !memcmp(d, "RIFF", 4) && !memcmp(d + 8, "WEBP", 4)) return 1;
    if (n >= 2 && d[0] == 'B' && d[1] == 'M') return 1;
    if (n >= 4 && (!memcmp(d, "II*\0", 4) || !memcmp(d, "MM\0*", 4))) return 1;
    return 0;
}

/* True when the bytes start like an MP4 or QuickTime movie (images.is_video). */
static int video_kind(const uint8_t* d, size_t n) {
    static const char* const atoms[] = {"ftyp", "moov", "mdat", "wide", "free", "skip"};
    if (n <= 12) return 0;
    for (size_t i = 0; i < sizeof atoms / sizeof *atoms; i++)
        if (!memcmp(d + 4, atoms[i], 4)) return 1;
    return 0;
}

/* images._decode_data_url: what is said of a base64 data URL of one kind of file. */
typedef struct {
    const char* prefix;  /* "data:image/" */
    size_t limit;
    const char *bad_url, *too_big, *bad_base64, *empty_or_big;
} DataKind;

static const DataKind picture_data = {"data:image/", PICTURE_MAX_BYTES, "only base64 data:image/... URLs are supported for pictures",
                                      "a picture exceeds 16 MiB", "a picture is not valid base64",
                                      "a picture is empty or exceeds 16 MiB"};
static const DataKind video_data = {"data:video/", VIDEO_MAX_BYTES, "only base64 data:video/... URLs are supported for videos",
                                    "a video exceeds 20 MiB", "a video is not valid base64",
                                    "a video is empty or exceeds 20 MiB"};

static uint8_t* decode_data_url(const char* url, size_t n, const DataKind* kind, size_t* size, const char** why) {
    const char* comma = memchr(url, ',', n);
    static const char suffix[] = ";base64";
    const size_t prefix_n = strlen(kind->prefix);
    size_t head = comma ? (size_t)(comma - url) : 0;
    if (!comma || head < prefix_n + sizeof suffix - 1 || memcmp(url, kind->prefix, prefix_n) ||
        memcmp(url + head - (sizeof suffix - 1), suffix, sizeof suffix - 1)) {
        *why = kind->bad_url;
        return NULL;
    }
    const char* payload = comma + 1;
    size_t payload_n = n - head - 1;
    if (payload_n > kind->limit * 4 / 3 + 4) {
        *why = kind->too_big;
        return NULL;
    }
    uint8_t* data = base64_decode(payload, payload_n, size);
    if (!data) {
        *why = kind->bad_base64;
        return NULL;
    }
    if (*size == 0 || *size > kind->limit) {
        free(data);
        *why = kind->empty_or_big;
        return NULL;
    }
    return data;
}

uint8_t* picture_decode_url(const char* url, size_t n, size_t* size, const char** why) {
    uint8_t* data = decode_data_url(url, n, &picture_data, size, why);
    if (data && !picture_kind(data, *size)) {
        free(data);
        *why = "a picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF image";
        return NULL;
    }
    return data;
}

uint8_t* video_decode_url(const char* url, size_t n, size_t* size, const char** why) {
    uint8_t* data = decode_data_url(url, n, &video_data, size, why);
    if (data && !video_kind(data, *size)) {
        free(data);
        *why = "a video is not an MP4 or QuickTime movie";
        return NULL;
    }
    return data;
}

static void store_drop(size_t index) {
    store_bytes -= store[index].size;
    free(store[index].data);
    store[index] = store[--store_count];
}

void picture_add(Buf* out, const uint8_t* data, size_t size, int video) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)size, digest);
    char name[PICTURE_NAME_N + 1];
    for (int i = 0; i < PICTURE_NAME_N / 2; i++) snprintf(name + 2 * i, 3, "%02x", digest[i]);
    if (video) {  /* "v" and the first 31 digits */
        memmove(name + 1, name, PICTURE_NAME_N - 1);
        name[0] = 'v';
    }
    pthread_mutex_lock(&store_lock);
    size_t found = store_count;
    for (size_t i = 0; i < store_count; i++) {
        if (!strcmp(store[i].name, name)) {
            found = i;
            break;
        }
    }
    if (found < store_count) {
        store[found].used = ++store_clock;
    } else {
        uint8_t* copy = malloc(size);
        if (copy) {
            memcpy(copy, data, size);
            if (store_count == store_capacity) {
                size_t capacity = store_capacity ? store_capacity * 2 : 16;
                Stored* grown = realloc(store, capacity * sizeof *store);
                if (grown) {
                    store = grown;
                    store_capacity = capacity;
                }
            }
            if (store_count < store_capacity) {
                Stored* entry = &store[store_count++];
                memcpy(entry->name, name, sizeof name);
                entry->data = copy;
                entry->size = size;
                entry->used = ++store_clock;
                store_bytes += size;
            } else {
                free(copy);
            }
        }
        while (store_bytes > PICTURE_STORE_BYTES && store_count > 1) {
            size_t oldest = 0;
            for (size_t i = 1; i < store_count; i++)
                if (store[i].used < store[oldest].used) oldest = i;
            store_drop(oldest);
        }
    }
    pthread_mutex_unlock(&store_lock);
    buf_puts(out, PICTURE_OPEN);
    buf_put(out, name, PICTURE_NAME_N);
    buf_puts(out, PICTURE_CLOSE);
}

int picture_marker_at(const char* text, size_t n, size_t i, char name[PICTURE_NAME_N + 1]) {
    if (n - i < PICTURE_MARKER_N || !is_open(text + i, n - i)) return 0;
    for (size_t k = 0; k < PICTURE_NAME_N; k++) {
        char c = text[i + 3 + k];
        /* A video's name starts with "v" instead of its first hex digit. */
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (k == 0 && c == 'v'))) return 0;
    }
    if (!is_close(text + i + 3 + PICTURE_NAME_N, n - i - 3 - PICTURE_NAME_N)) return 0;
    memcpy(name, text + i + 3, PICTURE_NAME_N);
    name[PICTURE_NAME_N] = '\0';
    return 1;
}

static size_t count_markers(const char* text, size_t n, int videos_only) {
    size_t count = 0;
    char name[PICTURE_NAME_N + 1];
    for (size_t i = 0; i < n;) {
        if (picture_marker_at(text, n, i, name)) {
            if (!videos_only || name[0] == 'v') count++;
            i += PICTURE_MARKER_N;
        } else {
            i++;
        }
    }
    return count;
}

size_t picture_count(const char* text, size_t n) { return count_markers(text, n, 0); }

size_t video_count(const char* text, size_t n) { return count_markers(text, n, 1); }

static size_t replace_markers(Buf* out, const char* text, size_t n, const char* picture, const char* video) {
    size_t count = 0, from = 0;
    char name[PICTURE_NAME_N + 1];
    for (size_t i = 0; i < n;) {
        if (picture_marker_at(text, n, i, name)) {
            buf_put(out, text + from, i - from);
            buf_puts(out, name[0] == 'v' ? video : picture);
            count++;
            i += PICTURE_MARKER_N;
            from = i;
        } else {
            i++;
        }
    }
    buf_put(out, text + from, n - from);
    return count;
}

void picture_placeholder(Buf* out, const char* text, size_t n) {
    replace_markers(out, text, n, PICTURE_PLACEHOLDER, VIDEO_PLACEHOLDER);
}

size_t picture_strip(Buf* out, const char* text, size_t n) { return replace_markers(out, text, n, "", ""); }

static int make_directory(const char* path) { return mkdir(path, 0700) != 0 && errno != EEXIST ? -1 : 0; }

int picture_stage(const char* session_directory, const char* name, char* err, size_t errlen) {
    char images[4096], incoming[4096], temporary[4200], target[4200];
    if (snprintf(images, sizeof images, "%s/images", session_directory) >= (int)sizeof images ||
        snprintf(incoming, sizeof incoming, "%s/images/incoming", session_directory) >= (int)sizeof incoming ||
        snprintf(temporary, sizeof temporary, "%s/.incoming-XXXXXX", incoming) >= (int)sizeof temporary ||
        snprintf(target, sizeof target, "%s/%s", incoming, name) >= (int)sizeof target) {
        snprintf(err, errlen, "the session path is too long");
        return -1;
    }
    pthread_mutex_lock(&store_lock);
    Stored* picture = NULL;
    for (size_t i = 0; i < store_count; i++) {
        if (!strcmp(store[i].name, name)) {
            picture = &store[i];
            picture->used = ++store_clock;
            break;
        }
    }
    int fd = -1, rc = -1;
    if (!picture) {
        snprintf(err, errlen, "a picture of this conversation is no longer available; send it again");
    } else if (make_directory(images) != 0 || make_directory(incoming) != 0 || (fd = mkstemp(temporary)) < 0) {
        snprintf(err, errlen, "could not stage a picture: %s", strerror(errno));
    } else {
        size_t done = 0;
        while (done < picture->size) {
            ssize_t put = write(fd, picture->data + done, picture->size - done);
            if (put < 0 && errno == EINTR) continue;
            if (put <= 0) break;
            done += (size_t)put;
        }
        if (done != picture->size || close(fd) != 0 || rename(temporary, target) != 0) {
            snprintf(err, errlen, "could not stage a picture: %s", strerror(errno));
            unlink(temporary);
        } else {
            rc = 0;
        }
        fd = -1;
    }
    if (fd >= 0) {
        close(fd);
        unlink(temporary);
    }
    pthread_mutex_unlock(&store_lock);
    return rc;
}
