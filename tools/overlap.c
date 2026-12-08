/* overlap.c — how much of an eval file also occurs verbatim in a training file.
 *
 * For each eval byte position, mark it "covered" if some L-byte window that
 * contains it (entirely inside one document, NUL-free) also occurs in the
 * training file.  Uses a 64-bit rolling hash (Rabin-Karp); collisions are
 * possible but negligible at 2^-64 per pair for a statistic.
 *
 * usage: overlap TRAIN EVAL [L=32] [train_bytes=all]
 * prints: covered fraction overall, and per-document coverage histogram.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static unsigned char *slurp(const char *fn, size_t *n, size_t cap) {
    FILE *f = fopen(fn, "rb");
    if (!f) { perror(fn); exit(1); }
    fseeko(f, 0, SEEK_END); size_t sz = (size_t)ftello(f); fseeko(f, 0, SEEK_SET);
    if (cap && sz > cap) sz = cap;
    unsigned char *b = malloc(sz + 1);
    if (!b || fread(b, 1, sz, f) != sz) { fprintf(stderr, "read fail\n"); exit(1); }
    fclose(f); *n = sz; return b;
}

#define BASE 0x100000001b3ull
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: overlap TRAIN EVAL [L] [train_bytes]\n"); return 1; }
    int L = argc > 3 ? atoi(argv[3]) : 32;
    size_t cap = argc > 4 ? strtoull(argv[4], 0, 10) : 0;
    size_t nt, ne;
    unsigned char *ev = slurp(argv[2], &ne, 0);
    uint64_t pw = 1; for (int i = 0; i < L; i++) pw *= BASE;
    /* hash set of eval windows (open addressing) */
    size_t cap2 = 1; while (cap2 < ne * 2) cap2 <<= 1;
    uint64_t *set = calloc(cap2, 8); uint32_t *where = calloc(cap2, 4);
    unsigned char *hit = calloc(ne, 1);   /* window starting here occurs in train */
    uint64_t h = 0; int run = 0;
    for (size_t i = 0; i < ne; i++) {
        if (!ev[i]) { run = 0; h = 0; continue; }
        h = h * BASE + ev[i] + 1; run++;
        if (run > L) h -= pw * (ev[i - L] + 1);
        if (run >= L) {
            uint64_t k = h | 1; size_t s = (k * 0x9E3779B97F4A7C15ull) & (cap2 - 1);
            while (set[s] && set[s] != k) s = (s + 1) & (cap2 - 1);
            set[s] = k; where[s] = (uint32_t)(i + 1 - L);
        }
    }
    unsigned char *tr = slurp(argv[1], &nt, cap);
    /* scan train; for each matching window mark all eval starts with that hash.
     * Duplicate eval windows share one slot; resolve by marking via a second pass. */
    unsigned char *seen = calloc(cap2, 1);
    h = 0; run = 0;
    for (size_t i = 0; i < nt; i++) {
        if (!tr[i]) { run = 0; h = 0; continue; }
        h = h * BASE + tr[i] + 1; run++;
        if (run > L) h -= pw * (tr[i - L] + 1);
        if (run >= L) {
            uint64_t k = h | 1; size_t s = (k * 0x9E3779B97F4A7C15ull) & (cap2 - 1);
            while (set[s] && set[s] != k) s = (s + 1) & (cap2 - 1);
            if (set[s]) seen[s] = 1;
        }
    }
    h = 0; run = 0;
    for (size_t i = 0; i < ne; i++) {
        if (!ev[i]) { run = 0; h = 0; continue; }
        h = h * BASE + ev[i] + 1; run++;
        if (run > L) h -= pw * (ev[i - L] + 1);
        if (run >= L) {
            uint64_t k = h | 1; size_t s = (k * 0x9E3779B97F4A7C15ull) & (cap2 - 1);
            while (set[s] && set[s] != k) s = (s + 1) & (cap2 - 1);
            if (seen[s]) hit[i + 1 - L] = 1;
        }
    }
    /* coverage */
    size_t text = 0, cov = 0; int left = 0;
    size_t docs = 0, hist[11] = {0}; size_t dtext = 0, dcov = 0;
    for (size_t i = 0; i < ne; i++) {
        if (!ev[i]) {
            if (dtext) { hist[dcov * 10 / dtext]++; docs++; }
            dtext = dcov = 0; left = 0; continue;
        }
        if (hit[i]) left = L;
        text++; dtext++;
        if (left > 0) { cov++; dcov++; left--; }
    }
    printf("L=%d train_bytes=%zu eval_text=%zu covered=%.4f docs=%zu\n", L, nt, text, (double)cov / text, docs);
    printf("per-doc coverage deciles (0-10%%,...,100%%):");
    for (int i = 0; i <= 10; i++) printf(" %zu", hist[i]);
    printf("\n");
    return 0;
}
