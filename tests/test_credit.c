#include <assert.h>
#include "../bench/credit.h"

int main(void) {
    for (int s = -2047; s <= 2047; ++s) {
        assert(credit_direction(s, 1, s) == 0);
        assert(credit_direction(s, -1, -s) == 0);
        assert(credit_direction(s, 0, -2047) == s);
        assert(credit_direction(s, 0, 2047) == s);
    }
    assert(credit_direction(2047, -1, 2047) == 4094);
    assert(credit_direction(-2047, 1, 2047) == -4094);
    assert(credit_direction(600, 1, 700) < 0);
    assert(credit_direction(600, 1, 500) > 0);
    for (int q = 1; q <= 4095; ++q) {
        assert(credit_apm_error(q, q, 0, 0, 1, 1, 65536, 65536) == 4096 - q);
        assert(credit_apm_error(q, q, 128, 128, 0, 0, 65536, 65536) == -q);
    }
    assert(credit_apm_error(2048, 2048, -100, 128, 1, 0, 65536, 65536) == 0);
    assert(credit_apm_error(2048, 1, 3000, 3000, 1, 0, 0, 65536) == 8192);
    assert(credit_apm_error(2048, 4095, 3000, 3000, 0, 0, 0, 65536) == -8192);
}
