#ifndef BI_GPT_LONG_MATCH_H
#define BI_GPT_LONG_MATCH_H

#include <limits.h>
#include <stdint.h>

/* The seed is the old -m candidate with an already-verified 4-byte context.
 * The retained source is the next byte after a successful prediction. It
 * must be strictly before pos, including when the match overlaps itself. */
#define LM_BUCKETS 6u
#define LM_FIRST_RUN 4u

typedef struct {
    long next;
    unsigned run;
    unsigned bucket;
    unsigned char predicted;
    uint16_t hit[LM_BUCKETS][8]; /* Q16 empirical hit probability */
} LongMatch;

static inline void lm_init(LongMatch *lm) {
    lm->run = 0;
    for (unsigned i = 0; i < LM_BUCKETS; ++i)
        for (unsigned j = 0; j < 8; ++j)
            lm->hit[i][j] = 32768u; /* no confidence until evidence arrives */
}

static inline void lm_begin(LongMatch *lm, const unsigned char *buf, long pos, long seed) {
    if (!lm->run || lm->next < 0 || lm->next >= pos) {
        lm->run = 0;
        if (seed < 0 || seed >= pos) return;
        lm->next = seed;
        lm->run = 1;
    }
    lm->predicted = buf[lm->next];
    unsigned r = lm->run;
    lm->bucket = r < 8 ? 0 : r < 16 ? 1 : r < 32 ? 2 : r < 64 ? 3 : r < 256 ? 4 : 5;
}

static inline int lm_predict(const LongMatch *lm, unsigned bit, unsigned c0, unsigned base, unsigned *slot) {
    *slot = 0;
    if (lm->run < LM_FIRST_RUN || ((unsigned)lm->predicted >> (8u - bit)) != (c0 & ((1u << bit) - 1u)))
        return (int)base;
    *slot = 1u + lm->bucket * 8u + bit;
    /* An exponentially trained candidate is allowed to replace the baseline
     * when confident, while retaining 1/16 baseline mass for calibration.
     * If learned confidence is weak, stay close to the original model. */
    unsigned qhit = (lm->hit[lm->bucket][bit] + 8u) >> 4;
    if (qhit <= 2048u) return (int)base;
    unsigned weight = qhit - 2048u;
    if (weight > 1920u) weight = 1920u;
    unsigned q = ((lm->predicted >> (7u - bit)) & 1u) ? qhit : 4096u - qhit;
    unsigned p = ((2048u - weight) * base + weight * q + 1024u) >> 11;
    return p < 1u ? 1 : p > 4095u ? 4095 : (int)p;
}

static inline void lm_learn(LongMatch *lm, unsigned slot, unsigned target) {
    if (slot) {
        unsigned i = slot - 1u;
        unsigned expected = (lm->predicted >> (7u - (i & 7u))) & 1u;
        uint16_t *hit = &lm->hit[i >> 3][i & 7u];
        unsigned p = *hit;
        *hit = (uint16_t)(expected == target ? p + ((65535u - p + 64u) >> 7)
                                            : p - ((p + 64u) >> 7));
    }
}

static inline void lm_end(LongMatch *lm, unsigned char observed) {
    if (!lm->run) return;
    if (lm->predicted != observed) lm->run = 0;
    else {
        ++lm->next;
        if (lm->run < UINT_MAX) ++lm->run;
    }
}
#endif
