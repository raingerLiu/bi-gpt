#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <string.h>
#include "../bench/group_mixer.h"

_Static_assert(sizeof(GroupMixer) == 4096, "unexpected mixer footprint");

static void test_identity(void) {
    GroupMixer gm;
    gm_init(&gm);
    for (unsigned c0 = 0; c0 < 256; ++c0) {
        for (int matched = 0; matched <= 1; ++matched) {
            for (int d = -GM_LOGIT_LIMIT; d <= GM_LOGIT_LIMIT; ++d) {
                const int x[GM_INPUTS] = {d, INT_MIN, INT_MAX, 123};
                GroupMixerPrediction pred;
                assert(gm_predict(&gm, c0, matched, x, &pred) == d);
                assert(pred.logit == d);
                assert(pred.context == 2 * c0 + (unsigned)matched);
                assert(pred.input[0] == d && pred.input[1] == -GM_LOGIT_LIMIT);
                assert(pred.input[2] == GM_LOGIT_LIMIT && pred.input[3] == 123);
            }
        }
    }

    const int x[GM_INPUTS] = {INT_MIN, 0, 0, 0};
    GroupMixerPrediction pred;
    assert(gm_predict(&gm, UINT_MAX, -1, x, &pred) == -GM_LOGIT_LIMIT);
    assert(pred.context == GM_CONTEXTS - 1u);
    const int y[GM_INPUTS] = {INT_MAX, 0, 0, 0};
    assert(gm_predict(&gm, 1, 0, y, NULL) == GM_LOGIT_LIMIT);
}

static void test_update_and_context(void) {
    GroupMixer gm;
    GroupMixerPrediction pred;
    gm_init(&gm);
    int x[GM_INPUTS] = {0, 1000, -500, 0};
    assert(gm_predict(&gm, 13, 1, x, &pred) == 0);
    x[1] = -1000;  /* learn uses the saved original features */
    gm_learn(&gm, &pred, 2048, 1);
    x[1] = 1000;
    assert(gm.weight[pred.context][0] == GM_WEIGHT_ONE);
    assert(gm.weight[pred.context][1] == 63);
    assert(gm.weight[pred.context][2] == -31);
    assert(gm.weight[pred.context][3] == 0);
    assert(gm_predict(&gm, 13, 1, x, &pred) == 19);
    assert(gm_predict(&gm, 13, 0, x, NULL) == 0);
    assert(gm_predict(&gm, 12, 1, x, NULL) == 0);
    gm_learn(&gm, &pred, 2048, 0);
    assert(gm_predict(&gm, 13, 1, x, NULL) == 0);

    const int zero[GM_INPUTS] = {0};
    gm_predict(&gm, 255, 1, zero, &pred);
    GroupMixer before = gm;
    gm_learn(&gm, &pred, 2048, 1);
    assert(memcmp(gm.weight, before.weight, sizeof gm.weight) == 0);
    gm_predict(&gm, 13, 1, x, &pred);
    gm_learn(&gm, &pred, INT_MIN, 0); /* clamp to zero error */
    gm_learn(&gm, &pred, INT_MAX, 1);
    assert(memcmp(gm.weight, before.weight, sizeof gm.weight) == 0);
}

static void test_rails_and_step_bounds(void) {
    for (int sign = -1; sign <= 1; sign += 2) {
        GroupMixer gm;
        GroupMixerPrediction pred;
        gm_init(&gm);
        const int top = sign * GM_LOGIT_LIMIT;
        const int x[GM_INPUTS] = {top, top, -top, top};
        assert(gm_predict(&gm, 1, 0, x, &pred) == top);
        GroupMixer before = gm;
        /* Nontrivial outward gradient: this specifically tests the rail
         * guard rather than gradient rounding at extreme probabilities. */
        gm_learn(&gm, &pred, sign == 1 ? 3072 : 1024, sign == 1);
        assert(memcmp(gm.weight, before.weight, sizeof gm.weight) == 0);

        gm_learn(&gm, &pred, sign == 1 ? INT_MAX : INT_MIN, sign == -1);
        const int16_t *w = gm.weight[pred.context];
        assert(w[0] == GM_WEIGHT_ONE - GM_STEP_LIMIT);
        assert(w[1] == -GM_STEP_LIMIT && w[2] == GM_STEP_LIMIT);
        assert(w[3] == -GM_STEP_LIMIT);
        assert(gm_predict(&gm, 1, 0, x, NULL) == sign * 1791);

        /* Force the largest legal dot magnitude. Output must remain a
         * legal squash-table index and training must move it inward. */
        for (unsigned i = 0; i < GM_INPUTS; ++i)
            gm.weight[pred.context][i] = (int16_t)(i == 2 ? -GM_WEIGHT_LIMIT : GM_WEIGHT_LIMIT);
        assert(gm_predict(&gm, 1, 0, x, &pred) == top);
        gm_learn(&gm, &pred, sign == 1 ? 4094 : 1, sign == -1);
        assert(w[0] == GM_WEIGHT_LIMIT - GM_STEP_LIMIT);
        assert(w[2] == -GM_WEIGHT_LIMIT + GM_STEP_LIMIT);
        for (unsigned i = 1; i < 64; ++i) {
            if (gm_predict(&gm, 1, 0, x, &pred) != top) break;
            gm_learn(&gm, &pred, sign == 1 ? 4094 : 1, sign == -1);
        }
        assert(sign * gm_predict(&gm, 1, 0, x, NULL) < GM_LOGIT_LIMIT);
    }
}

static void test_weight_limits(void) {
    GroupMixer gm;
    GroupMixerPrediction pred;
    gm_init(&gm);
    const int x[GM_INPUTS] = {0, 200, -150, 8};
    for (int bit = 1; bit >= 0; --bit) {
        int sign = bit ? 1 : -1;
        for (unsigned i = 0; i < 3000; ++i) {
            gm_predict(&gm, 255, 1, x, &pred);
            gm_learn(&gm, &pred, 2048, bit);
            for (unsigned j = 0; j < GM_INPUTS; ++j)
                assert(gm.weight[pred.context][j] >= -GM_WEIGHT_LIMIT &&
                       gm.weight[pred.context][j] <= GM_WEIGHT_LIMIT);
        }
        const int16_t *w = gm.weight[pred.context];
        assert(w[0] == GM_WEIGHT_ONE);
        assert(w[1] == sign * GM_WEIGHT_LIMIT && w[2] == -sign * GM_WEIGHT_LIMIT);
        /* +/- 8 * 2048 is exactly half of one step: no sign bias. */
        assert(w[3] == (bit ? 3000 : 0));
        assert(sign * gm_predict(&gm, 255, 1, x, NULL) >= 700);
    }
    gm_init(&gm);
    assert(gm_predict(&gm, 255, 1, x, NULL) == 0);
}

int main(void) {
    test_identity();
    test_update_and_context();
    test_rails_and_step_bounds();
    test_weight_limits();
    return 0;
}
