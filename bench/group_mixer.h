#ifndef BI_GPT_GROUP_MIXER_H
#define BI_GPT_GROUP_MIXER_H

#include <stdint.h>

/* W27 second stage for q3's logits (log-odds scaled by 256).
 * logits[0] is the original whole-model dot / sum(abs(weight)); logits[1..3]
 * are the same normalization over disjoint, fixed groups. Fill missing or
 * zero-weight groups with zero. Keep slot assignments stable across bits.
 * This stage does not normalize or squash; its output indexes q3's squash
 * table at d + 2048, before the APMs. Pass the same slots, c0 and match
 * status in every prediction path (including encode and decode). */
enum {
    GM_INPUTS = 4,
    GM_CONTEXTS = 512,            /* 8-bit c0 (sentinel + prefix), 1 match bit */
    GM_LOGIT_LIMIT = 2047,
    GM_PROB_ONE = 4096,           /* q3 probability scale */
    GM_WEIGHT_SHIFT = 12,         /* signed Q12 weights */
    GM_WEIGHT_ONE = 1 << GM_WEIGHT_SHIFT,
    GM_WEIGHT_LIMIT = 2 * GM_WEIGHT_ONE,
    GM_LEARN_SHIFT = 15,          /* +1 is half the nominal learning rate */
    GM_STEP_LIMIT = GM_WEIGHT_ONE >> 5  /* at most 1/32 weight per observation */
};

typedef struct {
    int16_t weight[GM_CONTEXTS][GM_INPUTS];  /* 4 KiB, no heap or tables */
} GroupMixer;

typedef struct {
    int16_t input[GM_INPUTS];
    unsigned context;
    int logit;
} GroupMixerPrediction;

static inline int gm_clip(int x, int lo, int hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

/* Both dot and gradient products fit int32_t with room for the rounding
 * bias. Round nearest, ties away from zero, without shifting a negative. */
static inline int gm_round_shift(int32_t x, unsigned shift) {
    int32_t bias = INT32_C(1) << (shift - 1u);
    return (int)(x < 0 ? -(((-x) + bias) >> shift) : (x + bias) >> shift);
}

static inline void gm_init(GroupMixer *gm) {
    for (unsigned ctx = 0; ctx < GM_CONTEXTS; ++ctx) {
        gm->weight[ctx][0] = GM_WEIGHT_ONE;
        for (unsigned i = 1; i < GM_INPUTS; ++i) gm->weight[ctx][i] = 0;
    }
}

/* c0 is the pre-bit prefix, and matched is true for any nonzero value.
 * Save the prediction for one subsequent gm_learn, or pass NULL (e.g. for
 * dump or generation probability queries). At initialization d is exactly
 * the original clamped global logit, independent of the groups. */
static inline int gm_predict(const GroupMixer *gm, unsigned c0, int matched,
                             const int logits[GM_INPUTS], GroupMixerPrediction *saved) {
    GroupMixerPrediction pred;
    pred.context = ((c0 & 255u) << 1) | (unsigned)(matched != 0);
    const int16_t *w = gm->weight[pred.context];
    int32_t dot = 0;
    for (unsigned i = 0; i < GM_INPUTS; ++i) {
        pred.input[i] = (int16_t)gm_clip(logits[i], -GM_LOGIT_LIMIT, GM_LOGIT_LIMIT);
        dot += (int32_t)w[i] * pred.input[i];
    }
    pred.logit = gm_clip(gm_round_shift(dot, GM_WEIGHT_SHIFT),
                         -GM_LOGIT_LIMIT, GM_LOGIT_LIMIT);
    if (saved) *saved = pred;
    return pred.logit;
}

/* Train exactly once after observing the bit, using the PRE-APM squash of
 * pred->logit (p12). Neither first-stage state nor APM state is modified.
 * This is a quantized logistic gradient, with a nominal rate of 1/128 for
 * log-odds scaled by 256. At either output rail, suppress steps that would
 * push farther out, but keep the full bounded step on a wrong prediction.
 * Step and weight clips also bound surprises and repeated correlated inputs. */
static inline void gm_learn(GroupMixer *gm, const GroupMixerPrediction *pred,
                            int p12, int bit) {
    int err = (bit ? GM_PROB_ONE : 0) - gm_clip(p12, 0, GM_PROB_ONE);
    if (!err || (err < 0 && pred->logit == -GM_LOGIT_LIMIT) ||
                (err > 0 && pred->logit == GM_LOGIT_LIMIT)) return;

    int16_t *w = gm->weight[pred->context];
    for (unsigned i = 0; i < GM_INPUTS; ++i) {
        int step = gm_round_shift((int32_t)err * pred->input[i], GM_LEARN_SHIFT);
        step = gm_clip(step, -GM_STEP_LIMIT, GM_STEP_LIMIT);
        w[i] = (int16_t)gm_clip(w[i] + step, -GM_WEIGHT_LIMIT, GM_WEIGHT_LIMIT);
    }
}

#endif
