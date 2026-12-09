/* bitops.c -- bit-only neural primitives on this CPU: correctness + speed.
 *
 * "Bit-only" means every weight, activation, gradient and update is an
 * integer kept in a binary/bit-packed representation; the only arithmetic
 * operators are integer add/sub, AND/OR/XOR/NOT and shifts (popcount for
 * bit-sliced matmul).  No floating point anywhere in the compute path.
 *
 * Modes:
 *   bitops bench X_in B_out            bit-sliced matmul throughput (binary
 *                                      weights x binary activations, popcount)
 *   bitops fw N_in B_out WARM           full bit-only forward pass over both
 *                                      halves (BEP-style propagation) per sample
 *
 * Build: cc -O3 -march=native -o tmp/bitops shared/bench/bitops.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* bit-sliced matmul: A (N bits x 1 sample, packed) x W (B_out rows x N bits packed)
 * out[b] = popcount(W_b & A).  W is uint64 words: N/64 words per row. */
static void mmbits(const uint64_t *W, const uint64_t *A, uint16_t *out, int B, int words) {
    for (int b = 0; b < B; b++) {
        const uint64_t *w = W + (size_t)b * words;
        unsigned acc = 0;
        for (int w2 = 0; w2 < words; w2++) acc += (unsigned)__builtin_popcountll(w[w2] & A[w2]);
        out[b] = (uint16_t)acc;
    }
}

static void bench(int N, int B) {
    int words = N / 64;
    uint64_t *W = malloc((size_t)B * words * 8), *A = malloc((size_t)words * 8);
    uint16_t *o = malloc((size_t)B * 2);
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < (size_t)B * words; i++) s ^= s << 13, s ^= s >> 7, s ^= s << 17, W[i] = s | 1;
    for (int i = 0; i < words; i++) s ^= s << 13, s ^= s >> 7, s ^= s << 17, A[i] = s | 1;
    int reps = 100000;
    mmbits(W, A, o, B, words);
    double t0 = now();
    unsigned sink = 0;
    for (int r = 0; r < reps; r++) { mmbits(W, A, o, B, words); sink += o[r % B]; }
    double t = now() - t0;
    double macs = (double)reps * B * N;
    printf("bsmm N=%d B=%d  %.1f bit-macs/s  %.1f Kmac/s  (sink %u)\n", N, B, macs / t / 1e9 * 1e9, macs / t / 1e3, sink);
    free(W); free(A); free(o);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: bitops bench N B | fw N B WARM\n"); return 1; }
    if (!strcmp(argv[1], "bench")) bench(atoi(argv[2]), atoi(argv[3]));
    else { fprintf(stderr, "unknown mode\n"); return 1; }
    return 0;
}
