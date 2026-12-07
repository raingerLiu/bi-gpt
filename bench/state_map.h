#ifndef BI_GPT_STATE_MAP_H
#define BI_GPT_STATE_MAP_H

#include <stdint.h>

/* Both layouts reserve zero for an unseen bucket. The adaptive map is
 * separate per family and bit position; no corpus-wide global bit prior. */
enum { SM_OFF, SM_SUFFIX, SM_COUNTS };

static uint8_t sm_next[256][2], sm_gate[256], sm_n0[256], sm_n1[256];
static uint16_t sm_prior[256];

/* 1 = 0 observations, 2..3 = 1, ..., 128..255 = 7. The
 * leading sentinel is discarded and restored once the suffix is full. */
static inline unsigned sm_suffix_step(unsigned s, unsigned bit) {
    if (!s) s = 1;
    if (s >= 128) return 128 | (((s & 63) << 1) | bit);
    return (s << 1) | bit;
}

/* (n0,n1,last) where each count is 0..10; the last observation
 * distinguishes histories with the same count. Halve on overflow. */
static inline unsigned sm_count_state(unsigned n0, unsigned n1, unsigned last) {
    return 1 + 2 * (11 * n0 + n1) + last;
}

static inline void sm_init_states(int mode) {
    for (unsigned s = 0; s < 256; s++) {
        unsigned n0 = 0, n1 = 0;
        for (unsigned bit = 0; bit < 2; bit++) {
            if (mode == SM_SUFFIX) {
                for (unsigned u = s; bit == 0 && u > 1; u >>= 1) {
                    n1 += u & 1;
                    n0 += 1 - (u & 1);
                }
                sm_next[s][bit] = (uint8_t)sm_suffix_step(s, bit);
            } else if (s <= 242) {
                unsigned counts = s ? (s - 1) / 2 : 0;
                n0 = counts / 11;
                n1 = counts % 11;
                unsigned a = n0, b = n1;
                if ((bit ? b : a) == 10) { a >>= 1; b >>= 1; }
                sm_next[s][bit] = (uint8_t)sm_count_state(a + (1 - bit), b + bit, bit);
            }
        }
        sm_n0[s] = (uint8_t)n0;
        sm_n1[s] = (uint8_t)n1;
        unsigned n = n0 + n1;
        sm_gate[s] = !n ? 0 : n <= 2 ? 1 : n <= (mode == SM_SUFFIX ? 4u : 8u) ? 2 : 3;
        /* Q16 with one half observation per outcome. */
        sm_prior[s] = (uint16_t)(((n1 * 65536 + 32768) + (n + 1) / 2) / (n + 1));
    }
}

static inline int sm_predict(const uint16_t *map, unsigned s) {
    int p = (map[s] + 8) >> 4;
    return p < 1 ? 1 : p > 4095 ? 4095 : p;
}

static inline void sm_learn(uint16_t *map, unsigned s, unsigned bit) {
    if (s) {
        /* Symmetric nearest rounding; enough fractional bits to prevent
         * the 12-bit prediction from sticking far away from 0/1. */
        unsigned p = map[s];
        map[s] = (uint16_t)(bit ? p + ((65535u - p + 32) >> 6) : p - ((p + 32) >> 6));
    }
}
#endif
