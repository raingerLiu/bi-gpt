#include <assert.h>
#include <string.h>
#include "../bench/state_map.h"

int main(void) {
    uint16_t prob[256];
    for (int mode = SM_SUFFIX; mode <= SM_COUNTS; mode++) {
        sm_init_states(mode);
        memcpy(prob, sm_prior, sizeof prob);
        assert(sm_predict(prob, 0) == 2048);
        sm_learn(prob, 0, 0);
        sm_learn(prob, 0, 1);
        assert(sm_predict(prob, 0) == 2048 && sm_gate[0] == 0);
        for (unsigned seq = 0; seq < 1024; seq++) {
            unsigned s = 0, a = 0, b = 0;
            for (unsigned k = 0; k < 10; k++) {
                unsigned bit = seq >> k & 1;
                s = sm_next[s][bit];
                assert(s && sm_gate[s]);
                if (mode == SM_SUFFIX) {
                    unsigned n = k >= 6 ? 7 : k + 1;
                    b = 0;
                    for (unsigned j = 0; j < n; j++) b += seq >> (k - j) & 1;
                    a = n - b;
                } else {
                    if ((bit ? b : a) == 10) { a >>= 1; b >>= 1; }
                    a += !bit; b += bit;
                    assert((s - 1) % 2 == bit);
                }
                assert(sm_n0[s] == a && sm_n1[s] == b);
            }
        }
        for (unsigned bit = 0; bit < 2; bit++) {
            unsigned s = sm_next[0][bit];
            for (unsigned i = 0; i < 10000; i++) sm_learn(prob, s, bit);
            assert(sm_predict(prob, s) == (bit ? 4094 : 2));
        }
        assert(sm_predict(prob, sm_next[0][0]) + sm_predict(prob, sm_next[0][1]) == 4096);
    }
}
