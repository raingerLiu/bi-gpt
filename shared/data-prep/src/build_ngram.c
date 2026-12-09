/* build_ngram.c — exact token n-gram continuation statistics by sorting.
 *
 * For each context length c (number of previous tokens), every position i
 * >= c in TRAIN (uint16 tokens) contributes (hash48(t[i-c..i-1]), t[i]).
 * All pairs are radix-sorted; each distinct context keeps its total count
 * and its top-K next tokens with exact counts.  Output files in OUTDIR:
 *
 *   c<C>.key   uint64[M]   context hash48, strictly increasing
 *   c<C>.tot   uint32[M]   occurrences of the context
 *   c<C>.tok   uint16[M*K] top-K next tokens (by count desc; unused = 0, cnt 0)
 *   c<C>.cnt   uint32[M*K] their counts
 *
 * Contexts seen fewer than MINTOT times are dropped (they still count
 * nowhere).  The hash is reproduced in python (shared/eval/src/ngram_feats.py).
 *
 * usage: build_ngram TRAIN.u16 OUTDIR C1[,C2,...] [K=8] [MINTOT=2] [max_tokens] [PARTS=8]
 * PARTS splits the work by the top bits of the context hash (output order is
 * unchanged) so peak memory is ~2 bytes/token + 16 bytes/token / PARTS.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

static inline uint64_t ctx_hash(const uint16_t *t, int c) {
    uint64_t h = (uint64_t)c * 0x9E3779B97F4A7C15ull;
    for (int j = 0; j < c; j++) h = (h ^ (uint64_t)(t[j] + 1)) * 0x100000001b3ull;
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
    return h >> 16;   /* 48 bits */
}

static void radix_sort(uint64_t *a, uint64_t *tmp, size_t n) {
    static size_t cnt[65536];
    for (int pass = 0; pass < 4; pass++) {
        int sh = pass * 16;
        memset(cnt, 0, sizeof cnt);
        for (size_t i = 0; i < n; i++) cnt[(a[i] >> sh) & 0xFFFF]++;
        size_t s = 0;
        for (int b = 0; b < 65536; b++) { size_t c = cnt[b]; cnt[b] = s; s += c; }
        for (size_t i = 0; i < n; i++) tmp[cnt[(a[i] >> sh) & 0xFFFF]++] = a[i];
        uint64_t *x = a; a = tmp; tmp = x;
    }
    /* 4 passes: result back in original a */
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: build_ngram TRAIN.u16 OUTDIR C1[,C2..] [K] [MINTOT] [max_tokens]\n"); return 1; }
    int K = argc > 4 ? atoi(argv[4]) : 8;
    unsigned mintot = argc > 5 ? (unsigned)atoi(argv[5]) : 2;
    size_t maxtok = argc > 6 ? strtoull(argv[6], 0, 10) : 0;
    int parts = argc > 7 ? atoi(argv[7]) : 8, pbits = 0;
    while ((1 << pbits) < parts) pbits++;
    parts = 1 << pbits;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseeko(f, 0, SEEK_END); size_t n = (size_t)ftello(f) / 2; fseeko(f, 0, SEEK_SET);
    if (maxtok && n > maxtok) n = maxtok;
    uint16_t *t = malloc(n * 2);
    if (!t || fread(t, 2, n, f) != n) { fprintf(stderr, "read fail\n"); return 1; }
    fclose(f);
    size_t cap = 0; uint64_t *a = NULL, *tmp = NULL;
    char *list = strdup(argv[3]);
    for (char *tokc = strtok(list, ","); tokc; tokc = strtok(NULL, ",")) {
        int c = atoi(tokc);
        double t0 = now(), tsort = 0;
        char path[4096];
        FILE *fk, *ft, *fo, *fc;
#define OPEN(fp, ext) snprintf(path, sizeof path, "%s/c%d.%s", argv[2], c, ext); fp = fopen(path, "wb"); if (!fp) { perror(path); return 1; }
        OPEN(fk, "key"); OPEN(ft, "tot"); OPEN(fo, "tok"); OPEN(fc, "cnt");
        uint16_t *btok = calloc(K, 2); uint32_t *bcnt = calloc(K, 4);
        size_t kept = 0, kept_mass = 0, mall = 0;
        size_t psize[256] = {0};   /* exact partition sizes (mass is skewed for small c) */
        for (size_t q = (size_t)c; q < n; q++) psize[pbits ? ctx_hash(t + q - c, c) >> (48 - pbits) : 0]++;
        size_t need = 0;
        for (int p2 = 0; p2 < parts; p2++) if (psize[p2] > need) need = psize[p2];
        if (need > cap) {
            free(a); free(tmp); cap = need;
            a = malloc(cap * 8); tmp = malloc(cap * 8);
            if (!a || !tmp) { fprintf(stderr, "oom\n"); return 1; }
        }
        for (int part = 0; part < parts; part++) {
        size_t m = 0, i = 0;
        double ts = now();
        for (size_t q = (size_t)c; q < n; q++) {
            uint64_t hk = ctx_hash(t + q - c, c);
            if (pbits && (int)(hk >> (48 - pbits)) != part) continue;
            if (m == cap) { fprintf(stderr, "partition overflow\n"); return 1; }
            a[m++] = (hk << 16) | t[q];
        }
        radix_sort(a, tmp, m);
        tsort += now() - ts; mall += m;
        while (i < m) {
            uint64_t key = a[i] >> 16;
            size_t j = i; uint32_t tot = 0;
            memset(btok, 0, K * 2); memset(bcnt, 0, K * 4);
            while (j < m && (a[j] >> 16) == key) {
                size_t r = j; uint16_t tok = (uint16_t)a[j];
                while (r < m && a[r] == a[j]) r++;
                uint32_t cnt = (uint32_t)(r - j);
                tot += cnt;
                /* insert into top-K (desc) */
                if (cnt > bcnt[K - 1]) {
                    int p = K - 1;
                    while (p > 0 && bcnt[p - 1] < cnt) { bcnt[p] = bcnt[p - 1]; btok[p] = btok[p - 1]; p--; }
                    bcnt[p] = cnt; btok[p] = tok;
                }
                j = r;
            }
            if (tot >= mintot) {
                fwrite(&key, 8, 1, fk); fwrite(&tot, 4, 1, ft);
                fwrite(btok, 2, K, fo); fwrite(bcnt, 4, K, fc);
                kept++; kept_mass += tot;
            }
            i = j;
        }
        }
        size_t m = mall; double t1 = t0 + tsort;
        fclose(fk); fclose(ft); fclose(fo); fclose(fc);
        fprintf(stderr, "c=%d positions=%zu contexts_kept=%zu mass_kept=%.4f sort=%.1fs total=%.1fs\n",
                c, m, kept, (double)kept_mass / m, t1 - t0, now() - t0);
        free(btok); free(bcnt);
    }
    return 0;
}
