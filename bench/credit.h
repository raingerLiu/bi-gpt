#ifndef BI_GPT_CREDIT_H
#define BI_GPT_CREDIT_H

#include <stdint.h>

/* For d = sum(w[i] * s[i]) / sum(abs(w[i])), the numerator of
 * dd/dw[i] is s[i] - sign(w[i]) * d. At zero use the centered
 * subgradient of abs. This W25 ablation changes the update direction
 * only: existing learning rate, clipping, and pre-APM error are kept.
 */
static inline int credit_direction(int s, int w, int d) {
    if (w > 0) return s - d;
    if (w < 0) return s + d;
    return s;
}

/* Final BCE derivative with respect to the pre-APM logit, using the
 * two current interpolant slopes before their online update. Scale by
 * W0/S to keep the initial learning rate comparable to the baseline.
 * p and q are in [1,4095], K's reference weight is <= 65536. */
static inline int credit_apm_error(int q, int p, int a1_delta, int a2_delta,
                                   int bit, int no_apm, uint64_t norm, unsigned w0) {
    int a = no_apm ? 512 : 128 + 3 * a1_delta;
    int b = no_apm ? 256 : 128 + a2_delta;
    if (a <= 0 || b <= 0) return 0;
    if (a > 1024) a = 1024;
    if (b > 512) b = 512;
    if (norm < w0 / 2u) norm = w0 / 2u;
    unsigned truth = (unsigned)(bit ? p : 4096 - p);
    uint64_t num = (uint64_t)w0 * (unsigned)q * (unsigned)(4096 - q) * (unsigned)a * (unsigned)b;
    uint64_t den = norm * truth * UINT64_C(131072);
    uint64_t mag = (num + den / 2u) / den;
    if (mag > 8192) mag = 8192;
    return bit ? (int)mag : -(int)mag;
}

#endif
