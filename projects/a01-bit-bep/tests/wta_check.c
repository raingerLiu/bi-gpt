/* Local control for A01. Two binary prototypes compete by Hamming distance.
 * Correct a wrong winner on a single example. No train/test quality claim. */
#include <stdint.h>
#include <stdio.h>

static unsigned winner(unsigned x, const unsigned w[2]) {
    return __builtin_popcount(x ^ w[1]) < __builtin_popcount(x ^ w[0]);
}

static void update(unsigned x, unsigned target, unsigned w[2]) {
    unsigned got = winner(x, w);
    if (got == target) return;
    unsigned mismatch = x ^ w[target];
    unsigned match = ~(x ^ w[got]) & 15u;
    w[target] ^= mismatch & -mismatch;
    w[got] ^= match & -match;
}

int main(void) {
    unsigned tests = 0;
    for (unsigned x = 0; x < 16; ++x)
    for (unsigned a = 0; a < 16; ++a)
    for (unsigned b = 0; b < 16; ++b)
    for (unsigned y = 0; y < 2; ++y) {
        unsigned w[2] = {a, b};
        int wrong = winner(x, w) != y;
        int before = __builtin_popcount(w[y] ^ x) - __builtin_popcount(w[1-y] ^ x);
        update(x, y, w);
        int after = __builtin_popcount(w[y] ^ x) - __builtin_popcount(w[1-y] ^ x);
        if ((wrong && after >= before) || (!wrong && (a != w[0] || b != w[1]))) return 1;
        ++tests;
    }
    printf("PASS  A01 single-step WTA control: %u cases\n", tests);
    return 0;
}
