#include <assert.h>
#include "../bench/long_match.h"

int main(void) {
    static const unsigned char history[] = {0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa};
    LongMatch lm = {0};
    unsigned slot;
    lm_init(&lm);
    /* Invalid seed cannot read even when the history pointer is null. */
    lm_begin(&lm, 0, 0, 0);
    assert(lm_predict(&lm, 0, 1, 900, &slot) == 900 && slot == 0);
    /* Distance-one overlap is causal, and rejected seeds cannot replace it. */
    for (long pos = 1; pos <= 3; ++pos) {
        lm_begin(&lm, history, pos, pos == 1 ? 0 : pos);
        assert(lm.next == pos - 1);
        assert(lm_predict(&lm, 0, 1, 900, &slot) == 900 && slot == 0);
        lm_end(&lm, history[pos]);
    }
    lm_begin(&lm, history, 4, -1);
    assert(lm.run == 4 && lm.next == 3);
    assert(lm_predict(&lm, 0, 1, 900, &slot) == 900 && slot == 1);
    for (int i = 0; i < 2048; ++i) lm_learn(&lm, slot, 1);
    int p = lm_predict(&lm, 0, 1, 900, &slot);
    assert(p > 3800 && p <= 4095);
    assert(lm_predict(&lm, 1, 2, 3100, &slot) == 3100 && slot == 0);
    assert(lm_predict(&lm, 1, 3, 3100, &slot) == 3100 && slot == 2);
    for (int i = 0; i < 2048; ++i) lm_learn(&lm, slot, 0);
    p = lm_predict(&lm, 1, 3, 3100, &slot);
    assert(p > 0 && p < 300);
    lm_end(&lm, 0xab);
    assert(!lm.run);
    lm_begin(&lm, history, 5, 3);
    assert(lm.run == 1 && lm.next == 3);
    lm_end(&lm, 0xaa);
    lm_begin(&lm, 0, 4, -1); /* discard next equal to pos */
    assert(lm.run == 0);
}
