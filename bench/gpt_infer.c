/* gpt_infer.c -- single-thread incremental inference for the small GPT of
 * tools/train_gpt.py, from a flat binary written by tools/export_gpt.py
 * (fp32 or int8 per-row Linear weights; the int8 path quantizes each
 * activation vector to int8 with one scale and uses AVX-VNNI vpdpbusd).
 *
 * build: cc -O3 -march=native -o tmp/gpt_infer bench/gpt_infer.c -lm
 * usage: gpt_infer [opts] MODEL.bin score FILE.u16 [maxdocs] [skipdocs]
 *          score documents like train_gpt.evaluate(): each document starts at
 *          a 0 token, window ctx with stride ctx/2; every window is recomputed
 *          from scratch (RoPE positions restart at 0) so bits match python.
 *          The head (+softmax) runs only for positions whose target is scored.
 *        gpt_infer [opts] MODEL.bin gen PROMPT_TOKENS N [prompt.u16] [seed]
 *          prompt = first PROMPT_TOKENS tokens of prompt.u16 (default
 *          data/tok8k/dev.u16), then sample N tokens (temperature 1).  Once
 *          the KV cache holds ctx entries it becomes a ring (keys keep their
 *          absolute RoPE angle, so attention stays relative-position exact).
 * opts:  -p     per-section timing breakdown (rdtsc)
 *        -k16   fp16 KV cache (default fp32)
 *        -b B   gen only: B independent streams stepped together (weights
 *               are read once per B tokens); stream i uses seed+i and the
 *               prompt starting at token i*PROMPT_TOKENS.  Reports us per
 *               token summed over streams (throughput).
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>

#ifndef __AVXVNNI__
#error "needs AVX-VNNI (-march=native on Alder/Raptor Lake)"
#endif

static void die(const char *m) { fprintf(stderr, "error: %s\n", m); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void *zalloc(size_t n) { n = (n + 63) & ~(size_t)63; void *p = aligned_alloc(64, n); if (!p) die("oom"); memset(p, 0, n); return p; }

/* ---------------- profiling ---------------- */
enum { P_EMB, P_NORM, P_QKV, P_ATTN, P_O, P_FC, P_PR, P_HEAD, P_SMAX, P_N };
static const char *pname[P_N] = {"embed", "norm/quant/misc", "qkv", "attention", "o-proj", "fc+relu2", "pr", "head", "softmax/sample"};
static int prof;
static uint64_t pcyc[P_N], pt0;
static inline void ptick(int k) { if (prof) { uint64_t t = __rdtsc(); pcyc[k] += t - pt0; pt0 = t; } }
static inline void pstart(void) { if (prof) pt0 = __rdtsc(); }

/* ---------------- model ---------------- */
typedef struct {
    int out, in, q;
    const float *w;    /* fp32 [out][in] */
    const int8_t *qw;  /* int8 [out][in] */
    const float *sc;   /* per-row scale */
    int32_t *rs;       /* 128 * row sum of qw (u8 offset correction) */
} Lin;
typedef struct { int rows, cols, q; const float *w; const int8_t *qw; const float *sc; } Tab;
typedef struct { const float *n1, *n2; Lin qkv, o, fc, pr; } Layer;
typedef struct {
    int V, d, L, H, hd, ctx, nng, ng_rows, ng_dim, lin_q, emb_q, ng[8];
    float eps;
    const float *cos, *sin;
    Tab emb, ngemb[8];
    Lin ngproj[8];
    Layer *ly;
    const float *nf;
    Lin head;
    uint8_t *buf;
} Model;

static size_t off;
static const void *take(Model *m, size_t bytes, size_t fsz) {
    off = (off + 63) & ~(size_t)63;
    if (off + bytes > fsz) die("truncated model file");
    const void *p = m->buf + off; off += bytes; return p;
}
static void get_lin(Model *m, Lin *l, int out, int in, size_t fsz) {
    l->out = out; l->in = in; l->q = m->lin_q;
    if (out % 8) die("out dim must be a multiple of 8");
    if (!l->q) { if (in % 8) die("in dim must be a multiple of 8"); l->w = take(m, (size_t)out * in * 4, fsz); return; }
    l->qw = take(m, (size_t)out * in, fsz); l->sc = take(m, (size_t)out * 4, fsz);
    if (in % 32) { /* VNNI kernel needs in%32==0: fall back to dequantized fp32 */
        if (in % 8) die("in dim must be a multiple of 8");
        float *w = zalloc((size_t)out * in * 4);
        for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) w[(size_t)o * in + i] = l->qw[(size_t)o * in + i] * l->sc[o];
        l->w = w; l->q = 0; return;
    }
    l->rs = zalloc((size_t)out * 4);
    for (int o = 0; o < out; o++) { int32_t s = 0; for (int i = 0; i < in; i++) s += l->qw[(size_t)o * in + i]; l->rs[o] = 128 * s; }
}
static void get_tab(Model *m, Tab *t, int rows, int cols, size_t fsz) {
    t->rows = rows; t->cols = cols; t->q = m->emb_q;
    if (!t->q) t->w = take(m, (size_t)rows * cols * 4, fsz);
    else { t->qw = take(m, (size_t)rows * cols, fsz); t->sc = take(m, (size_t)rows * 4, fsz); }
}
static void tab_row(const Tab *t, int r, float *out) {
    if (!t->q) memcpy(out, t->w + (size_t)r * t->cols, t->cols * 4);
    else { const int8_t *q = t->qw + (size_t)r * t->cols; float s = t->sc[r]; for (int i = 0; i < t->cols; i++) out[i] = q[i] * s; }
}

static void load(Model *m, const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) die("cannot open model");
    fseek(f, 0, SEEK_END); size_t fsz = ftell(f); fseek(f, 0, SEEK_SET);
    m->buf = zalloc(fsz);
    if (fread(m->buf, 1, fsz, f) != fsz) die("read model");
    fclose(f);
    if (memcmp(m->buf, "BIGPT1\0\0", 8)) die("bad magic");
    int32_t h[19]; memcpy(h, m->buf + 8, sizeof h);
    if (h[0] != 1) die("bad version");
    m->V = h[1]; m->d = h[2]; m->L = h[3]; m->H = h[4]; m->ctx = h[5]; m->nng = h[6]; m->ng_rows = h[7]; m->ng_dim = h[8];
    m->lin_q = h[9]; m->emb_q = h[10]; for (int i = 0; i < 8; i++) m->ng[i] = h[11 + i];
    memcpy(&m->eps, m->buf + 8 + 4 * 19, 4);
    m->hd = m->d / m->H;
    if (m->hd % 8 || m->hd > 128 || m->d % 32 || m->nng > 8) die("unsupported dims");
    off = 256;
    int d = m->d, hh = m->hd / 2;
    m->cos = take(m, (size_t)m->ctx * hh * 4, fsz); m->sin = take(m, (size_t)m->ctx * hh * 4, fsz);
    get_tab(m, &m->emb, m->V, d, fsz);
    for (int i = 0; i < m->nng; i++) { get_tab(m, &m->ngemb[i], m->ng_rows, m->ng_dim, fsz); get_lin(m, &m->ngproj[i], d, m->ng_dim, fsz); }
    m->ly = calloc(m->L, sizeof(Layer));
    for (int l = 0; l < m->L; l++) {
        Layer *y = &m->ly[l];
        y->n1 = take(m, d * 4, fsz); get_lin(m, &y->qkv, 3 * d, d, fsz); get_lin(m, &y->o, d, d, fsz);
        y->n2 = take(m, d * 4, fsz); get_lin(m, &y->fc, 4 * d, d, fsz); get_lin(m, &y->pr, d, 4 * d, fsz);
    }
    m->nf = take(m, d * 4, fsz); get_lin(m, &m->head, m->V, d, fsz);
}

/* ---------------- kernels ---------------- */
/* lane i of result = horizontal sum of a_i */
static inline __m256 hsum8(__m256 a0, __m256 a1, __m256 a2, __m256 a3, __m256 a4, __m256 a5, __m256 a6, __m256 a7) {
    __m256 u0 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    __m256 u1 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
    return _mm256_add_ps(_mm256_permute2f128_ps(u0, u1, 0x20), _mm256_permute2f128_ps(u0, u1, 0x31));
}
static inline __m256i hsum8i(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i a4, __m256i a5, __m256i a6, __m256i a7) {
    __m256i u0 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    __m256i u1 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
    return _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31));
}
static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* Y[b] = W X[b] for b < B (X: B x in, Y: B x out, contiguous).  An 8-row block
 * of W is pulled from memory once and reused (from L1) for every stream. */
static void mm_f32(const float *W, const float *X, float *Y, int out, int in, int B) {
    for (int o = 0; o < out; o += 8) {
        const float *w = W + (size_t)o * in;
        for (int b = 0; b < B; b++) {
            const float *x = X + (size_t)b * in;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < in; i += 8) {
                __m256 xv = _mm256_load_ps(x + i);
                a0 = _mm256_fmadd_ps(_mm256_load_ps(w + 0 * in + i), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(w + 1 * in + i), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_load_ps(w + 2 * in + i), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_load_ps(w + 3 * in + i), xv, a3);
                a4 = _mm256_fmadd_ps(_mm256_load_ps(w + 4 * in + i), xv, a4);
                a5 = _mm256_fmadd_ps(_mm256_load_ps(w + 5 * in + i), xv, a5);
                a6 = _mm256_fmadd_ps(_mm256_load_ps(w + 6 * in + i), xv, a6);
                a7 = _mm256_fmadd_ps(_mm256_load_ps(w + 7 * in + i), xv, a7);
            }
            _mm256_store_ps(Y + (size_t)b * out + o, hsum8(a0, a1, a2, a3, a4, a5, a6, a7));
        }
    }
}

/* x (n floats, n%32==0) -> u8 = round(x/s)+128, returns s */
static float quant_act(const float *x, uint8_t *q, int n) {
    __m256 mx = _mm256_setzero_ps(), sgn = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < n; i += 8) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sgn, _mm256_load_ps(x + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4)); m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
    float m = _mm_cvtss_f32(m4);
    if (m == 0) { memset(q, 128, n); return 1.0f; }
    __m256 inv = _mm256_set1_ps(127.0f / m);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), x80 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 32) {
        __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(x + i), inv));
        __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(x + i + 8), inv));
        __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(x + i + 16), inv));
        __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(x + i + 24), inv));
        __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
        p = _mm256_permutevar8x32_epi32(p, perm);
        _mm256_store_si256((__m256i *)(q + i), _mm256_xor_si256(p, x80));
    }
    return m / 127.0f;
}

/* 4 rows x NB streams register block (12 independent vpdpbusd chains for NB=3) */
static inline __attribute__((always_inline)) void blk4(const Lin *l, int o, const uint8_t *XQ, const float *sx, float *Y, int b0, int NB) {
    int in = l->in, out = l->out;
    const int8_t *w = l->qw + (size_t)o * in;
    __m256i acc[4][3];
    for (int r = 0; r < 4; r++) for (int j = 0; j < NB; j++) acc[r][j] = _mm256_setzero_si256();
    for (int i = 0; i < in; i += 32) {
        __m256i xv[3];
        for (int j = 0; j < NB; j++) xv[j] = _mm256_load_si256((const __m256i *)(XQ + (size_t)(b0 + j) * in + i));
        for (int r = 0; r < 4; r++) {
            __m256i wv = _mm256_load_si256((const __m256i *)(w + (size_t)r * in + i));
            for (int j = 0; j < NB; j++) acc[r][j] = _mm256_dpbusd_avx_epi32(acc[r][j], xv[j], wv);
        }
    }
    __m128i rs = _mm_load_si128((const __m128i *)(l->rs + o));
    __m128 sc = _mm_load_ps(l->sc + o);
    for (int j = 0; j < NB; j++) {
        __m256i u = _mm256_hadd_epi32(_mm256_hadd_epi32(acc[0][j], acc[1][j]), _mm256_hadd_epi32(acc[2][j], acc[3][j]));
        __m128i s = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1)), rs);
        _mm_store_ps(Y + (size_t)(b0 + j) * out + o, _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(sc, _mm_set1_ps(sx[b0 + j]))));
    }
}

static void mm_q8(const Lin *l, const uint8_t *XQ, const float *sx, float *Y, int B) {
    int in = l->in, out = l->out;
    if (B >= 2) {
        for (int o = 0; o < out; o += 4) {
            int b = 0;
            for (; b + 3 <= B; b += 3) blk4(l, o, XQ, sx, Y, b, 3);
            if (B - b == 2) blk4(l, o, XQ, sx, Y, b, 2);
            else if (B - b == 1) blk4(l, o, XQ, sx, Y, b, 1);
        }
        return;
    }
    for (int o = 0; o < out; o += 8) {
        const int8_t *w = l->qw + (size_t)o * in;
        __m256i rs = _mm256_load_si256((const __m256i *)(l->rs + o));
        __m256 sc = _mm256_load_ps(l->sc + o);
        for (int b = 0; b < B; b++) {
            const uint8_t *xq = XQ + (size_t)b * in;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < in; i += 32) {
                __m256i xv = _mm256_load_si256((const __m256i *)(xq + i));
#define DP(r) a##r = _mm256_dpbusd_avx_epi32(a##r, xv, _mm256_load_si256((const __m256i *)(w + r * in + i)))
                DP(0); DP(1); DP(2); DP(3); DP(4); DP(5); DP(6); DP(7);
#undef DP
            }
            __m256i s = _mm256_sub_epi32(hsum8i(a0, a1, a2, a3, a4, a5, a6, a7), rs);
            _mm256_store_ps(Y + (size_t)b * out + o, _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(sc, _mm256_set1_ps(sx[b]))));
        }
    }
}

static uint8_t *qbuf; /* B x maxdim quantized activations */
static float qs[1024];
static void linear(const Lin *l, const float *X, float *Y, int B) {
    if (!l->q) { mm_f32(l->w, X, Y, l->out, l->in, B); return; }
    for (int b = 0; b < B; b++) qs[b] = quant_act(X + (size_t)b * l->in, qbuf + (size_t)b * l->in, l->in);
    ptick(P_NORM);
    mm_q8(l, qbuf, qs, Y, B);
}

/* exp (Cephes-style polynomial, ~1 ulp; inputs here are <= 0) */
static inline __m256 exp256(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
static float vmax(const float *p, int n) {
    __m256 m = _mm256_set1_ps(-INFINITY); int i = 0;
    for (; i + 8 <= n; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(p + i));
    float r[8]; _mm256_storeu_ps(r, m); float mm = r[0];
    for (int j = 1; j < 8; j++) if (r[j] > mm) mm = r[j];
    for (; i < n; i++) if (p[i] > mm) mm = p[i];
    return mm;
}
/* sum_i exp(p[i]-mx); if store, p[i] <- exp(p[i]-mx) */
static double expsum(float *p, int n, float mx, int store) {
    __m256 s = _mm256_setzero_ps(), mv = _mm256_set1_ps(mx); int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(p + i), mv));
        if (store) _mm256_storeu_ps(p + i, e);
        s = _mm256_add_ps(s, e);
    }
    double t = hsum(s);
    for (; i < n; i++) { float e = expf(p[i] - mx); if (store) p[i] = e; t += e; }
    return t;
}

static void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) { __m256 v = _mm256_load_ps(x + i); s = _mm256_fmadd_ps(v, v, s); }
    float r = 1.0f / sqrtf(hsum(s) / n + eps);
    __m256 rv = _mm256_set1_ps(r);
    for (int i = 0; i < n; i += 8) _mm256_store_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(x + i), rv), _mm256_load_ps(w + i)));
}
static void vadd(float *x, const float *y, int n) {
    for (int i = 0; i < n; i += 8) _mm256_store_ps(x + i, _mm256_add_ps(_mm256_load_ps(x + i), _mm256_load_ps(y + i)));
}

/* ---------------- state: B streams ---------------- */
typedef struct {
    int B, kv16;
    float *x, *xn, *qkv, *att, *h, *tmp, *logits; /* [B][dim] */
    float *sc, *cs, *sn;
    void *kc, *vc;  /* [B][L][H][ctx][hd], fp32 or fp16 */
    int *n;         /* tokens in cache per stream (<= ctx) */
    long *pos;      /* next RoPE position per stream */
} State;

static void state_init(State *s, const Model *m, int B, int kv16) {
    int d = m->d;
    s->B = B; s->kv16 = kv16;
    s->x = zalloc((size_t)B * d * 4); s->xn = zalloc((size_t)B * d * 4); s->qkv = zalloc((size_t)B * 3 * d * 4);
    s->att = zalloc((size_t)B * d * 4); s->h = zalloc((size_t)B * 4 * d * 4); s->tmp = zalloc((size_t)B * (d + m->ng_dim) * 4);
    s->logits = zalloc((size_t)B * m->V * 4);
    s->sc = zalloc((m->ctx + 8) * 4); s->cs = zalloc(m->hd * 2); s->sn = zalloc(m->hd * 2);
    size_t kv = (size_t)B * m->L * m->H * m->ctx * m->hd * (kv16 ? 2 : 4);
    s->kc = zalloc(kv); s->vc = zalloc(kv);
    qbuf = zalloc((size_t)B * 4 * d);
    s->n = calloc(B, sizeof(int)); s->pos = calloc(B, sizeof(long));
}

static void rope(float *v, const float *c, const float *sn, int hd) {
    for (int i = 0; i < hd / 2; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c[i] - b * sn[i]; v[2 * i + 1] = a * sn[i] + b * c[i];
    }
}

static inline __m256 ldkv(const void *p, size_t i, int kv16) {
    return kv16 ? _mm256_cvtph_ps(_mm_load_si128((const __m128i *)((const uint16_t *)p + i))) : _mm256_load_ps((const float *)p + i);
}

/* causal self-attention of stream b, layer l: q,k,v at s->qkv[b], output s->att[b] */
static void attention(const Model *m, State *s, int l, int b) {
    int d = m->d, hd = m->hd, H = m->H, ctx = m->ctx, hh = hd / 2, kv16 = s->kv16, nv = hd / 8;
    long pos = s->pos[b];
    const float *cs, *sn;
    if (pos < ctx) { cs = m->cos + pos * hh; sn = m->sin + pos * hh; }
    else { /* beyond the table: same float32 recipe as GPT.__init__ */
        for (int i = 0; i < hh; i++) {
            float inv = 1.0f / powf(10000.0f, (float)(2 * i) / hd);
            float t = (float)pos * inv; s->cs[i] = cosf(t); s->sn[i] = sinf(t);
        }
        cs = s->cs; sn = s->sn;
    }
    int slot = pos % ctx, n = s->n[b] < ctx ? s->n[b] + 1 : ctx;
    const float scale = 1.0f / sqrtf((float)hd);
    float *qkv = s->qkv + (size_t)b * 3 * d, *att = s->att + (size_t)b * d;
    for (int h = 0; h < H; h++) {
        float *q = qkv + h * hd, *k = qkv + d + h * hd, *v = qkv + 2 * d + h * hd;
        rope(q, cs, sn, hd); rope(k, cs, sn, hd);
        size_t base = ((((size_t)b * m->L + l) * H + h) * ctx) * hd, so = base + (size_t)slot * hd;
        void *K = s->kc, *Vc = s->vc;
        if (kv16) {
            for (int i = 0; i < hd; i += 8) {
                _mm_store_si128((__m128i *)((uint16_t *)K + so + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), 0));
                _mm_store_si128((__m128i *)((uint16_t *)Vc + so + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), 0));
            }
        } else { memcpy((float *)K + so, k, hd * 4); memcpy((float *)Vc + so, v, hd * 4); }
        float *sc = s->sc; int t = 0;
        for (; t + 8 <= n; t += 8) {
            size_t kk = base + (size_t)t * hd;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < hd; i += 8) {
                __m256 qv = _mm256_loadu_ps(q + i);
                a0 = _mm256_fmadd_ps(ldkv(K, kk + 0 * hd + i, kv16), qv, a0);
                a1 = _mm256_fmadd_ps(ldkv(K, kk + 1 * hd + i, kv16), qv, a1);
                a2 = _mm256_fmadd_ps(ldkv(K, kk + 2 * hd + i, kv16), qv, a2);
                a3 = _mm256_fmadd_ps(ldkv(K, kk + 3 * hd + i, kv16), qv, a3);
                a4 = _mm256_fmadd_ps(ldkv(K, kk + 4 * hd + i, kv16), qv, a4);
                a5 = _mm256_fmadd_ps(ldkv(K, kk + 5 * hd + i, kv16), qv, a5);
                a6 = _mm256_fmadd_ps(ldkv(K, kk + 6 * hd + i, kv16), qv, a6);
                a7 = _mm256_fmadd_ps(ldkv(K, kk + 7 * hd + i, kv16), qv, a7);
            }
            _mm256_storeu_ps(sc + t, _mm256_mul_ps(hsum8(a0, a1, a2, a3, a4, a5, a6, a7), _mm256_set1_ps(scale)));
        }
        for (; t < n; t++) {
            size_t kk = base + (size_t)t * hd; __m256 a = _mm256_setzero_ps();
            for (int i = 0; i < hd; i += 8) a = _mm256_fmadd_ps(ldkv(K, kk + i, kv16), _mm256_loadu_ps(q + i), a);
            sc[t] = hsum(a) * scale;
        }
        float mx = vmax(sc, n);
        float inv = (float)(1.0 / expsum(sc, n, mx, 1));
        __m256 o[16];
        for (int i = 0; i < nv; i++) o[i] = _mm256_setzero_ps();
        for (t = 0; t < n; t++) {
            __m256 p = _mm256_set1_ps(sc[t]); size_t vv = base + (size_t)t * hd;
            for (int i = 0; i < nv; i++) o[i] = _mm256_fmadd_ps(p, ldkv(Vc, vv + 8 * i, kv16), o[i]);
        }
        __m256 iv = _mm256_set1_ps(inv);
        for (int i = 0; i < nv; i++) _mm256_storeu_ps(att + h * hd + 8 * i, _mm256_mul_ps(o[i], iv));
    }
}

/* one token per stream through the model; logits -> s->logits[b] if want_head */
static void step(const Model *m, State *s, const int *tok, const int (*ngid)[8], int want_head) {
    int d = m->d, B = s->B;
    pstart();
    for (int b = 0; b < B; b++) {
        float *x = s->x + (size_t)b * d;
        tab_row(&m->emb, tok[b], x);
        for (int i = 0; i < m->nng; i++) {
            float *e = s->tmp + (size_t)b * (d + m->ng_dim), *pj = e + m->ng_dim;
            tab_row(&m->ngemb[i], ngid[b][i], e);
            linear(&m->ngproj[i], e, pj, 1);
            vadd(x, pj, d);
        }
    }
    ptick(P_EMB);
    for (int l = 0; l < m->L; l++) {
        const Layer *y = &m->ly[l];
        for (int b = 0; b < B; b++) rmsnorm(s->x + (size_t)b * d, y->n1, s->xn + (size_t)b * d, d, m->eps);
        ptick(P_NORM);
        linear(&y->qkv, s->xn, s->qkv, B);
        ptick(P_QKV);
        for (int b = 0; b < B; b++) attention(m, s, l, b);
        ptick(P_ATTN);
        linear(&y->o, s->att, s->xn, B);
        vadd(s->x, s->xn, B * d);
        ptick(P_O);
        for (int b = 0; b < B; b++) rmsnorm(s->x + (size_t)b * d, y->n2, s->xn + (size_t)b * d, d, m->eps);
        ptick(P_NORM);
        linear(&y->fc, s->xn, s->h, B);
        __m256 z = _mm256_setzero_ps();
        for (int i = 0; i < B * 4 * d; i += 8) { __m256 v = _mm256_max_ps(_mm256_load_ps(s->h + i), z); _mm256_store_ps(s->h + i, _mm256_mul_ps(v, v)); }
        ptick(P_FC);
        linear(&y->pr, s->h, s->xn, B);
        vadd(s->x, s->xn, B * d);
        ptick(P_PR);
    }
    for (int b = 0; b < B; b++) { if (s->n[b] < m->ctx) s->n[b]++; s->pos[b]++; }
    if (want_head) {
        for (int b = 0; b < B; b++) rmsnorm(s->x + (size_t)b * d, m->nf, s->xn + (size_t)b * d, d, m->eps);
        ptick(P_NORM);
        linear(&m->head, s->xn, s->logits, B);
        ptick(P_HEAD);
    }
}

/* hashed n-gram ids of the n-gram ending at doc position p (zeros before the doc),
 * bit-exact with train_gpt.ngram_ids (int64 wraparound, arithmetic shift) */
static void ngram_ids(const Model *m, const uint16_t *doc, long p, int *ids) {
    for (int i = 0; i < m->nng; i++) {
        int n = m->ng[i]; uint64_t h = 0;
        for (int j = 0; j < n; j++) { long q = p - (n - 1) + j; h = h * 8209u + (q >= 0 ? doc[q] : 0); }
        h = h * (uint64_t)(-7046029254386353131LL) + (uint64_t)n * 1000003u;
        ids[i] = (int)(((int64_t)h >> 23) & (m->ng_rows - 1));
    }
}

static void print_prof(double toks, double secs) {
    if (!prof) return;
    uint64_t tot = 0; for (int k = 0; k < P_N; k++) tot += pcyc[k];
    double t0 = now(); uint64_t c0 = __rdtsc(); while (now() - t0 < 0.05) ; double ghz = (__rdtsc() - c0) / ((now() - t0) * 1e9);
    fprintf(stderr, "breakdown (us/token over %.0f tokens):\n", toks);
    for (int k = 0; k < P_N; k++) fprintf(stderr, "  %-16s %8.2f  (%4.1f%%)\n", pname[k], pcyc[k] / ghz / 1e3 / toks, 100.0 * pcyc[k] / tot);
    fprintf(stderr, "  %-16s %8.2f   wall %.2f\n", "sum", tot / ghz / 1e3 / toks, secs * 1e6 / toks);
}

static uint16_t *read_u16(const char *path, long *n) {
    FILE *f = fopen(path, "rb"); if (!f) die("cannot open token file");
    fseek(f, 0, SEEK_END); *n = ftell(f) / 2; fseek(f, 0, SEEK_SET);
    uint16_t *t = malloc(*n * 2 + 2); if (fread(t, 2, *n, f) != (size_t)*n) die("read tokens");
    fclose(f);
    return t;
}

int main(int argc, char **argv) {
    int a = 1, kv16 = 0, B = 1;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "-p")) prof = 1;
        else if (!strcmp(argv[a], "-k16")) kv16 = 1;
        else if (!strcmp(argv[a], "-b") && a + 1 < argc) B = atoi(argv[++a]);
        else die("unknown option");
    }
    if (argc - a < 3 || B < 1 || B > 1024) {
        fprintf(stderr, "usage: %s [-p] [-k16] MODEL.bin score FILE.u16 [maxdocs] [skipdocs]\n"
                        "       %s [-p] [-k16] [-b B] MODEL.bin gen PROMPT_TOKENS N [prompt.u16] [seed]\n", argv[0], argv[0]);
        return 2;
    }
    Model m; memset(&m, 0, sizeof m); load(&m, argv[a]);
    fprintf(stderr, "model V=%d d=%d L=%d H=%d ctx=%d ng=%d lin=%s emb=%s kv=%s\n", m.V, m.d, m.L, m.H, m.ctx, m.nng,
            m.lin_q ? "int8" : "fp32", m.emb_q ? "int8" : "fp32", kv16 ? "fp16" : "fp32");
    if (!strcmp(argv[a + 1], "score")) {
        State s; state_init(&s, &m, 1, kv16);
        int ids[1][8] = {{0}};
        long nt; uint16_t *toks = read_u16(argv[a + 2], &nt);
        long maxdocs = argc > a + 3 ? atol(argv[a + 3]) : -1, skip = argc > a + 4 ? atol(argv[a + 4]) : 0;
        long *starts = malloc((nt + 2) * sizeof(long)); long ns = 0;
        for (long i = 0; i < nt; i++) if (toks[i] == 0) starts[ns++] = i;
        long ndoc = ns; starts[ns] = nt;
        if (skip > ndoc) skip = ndoc;
        long hi = maxdocs >= 0 && skip + maxdocs < ndoc ? skip + maxdocs : ndoc;
        double bits = 0; long scoredtok = 0, fwd = 0; int ctx = m.ctx;
        double t0 = now();
        for (long di = skip; di < hi; di++) {
            const uint16_t *doc = toks + starts[di]; long n = starts[di + 1] - starts[di];
            long scored = 1, st = 0;
            while (scored < n) {
                long en = st + ctx < n ? st + ctx : n;
                s.n[0] = 0; s.pos[0] = 0;
                for (long p = st; p < en; p++) {
                    if (m.nng) ngram_ids(&m, doc, p, ids[0]);
                    int head = p >= scored - 1 && p <= en - 2, tk = doc[p];
                    step(&m, &s, &tk, (const int (*)[8])ids, head); fwd++;
                    if (head) {
                        pstart();
                        float mx = vmax(s.logits, m.V);
                        double se = expsum(s.logits, m.V, mx, 0);
                        bits -= ((double)s.logits[doc[p + 1]] - mx - log(se)) / M_LN2;
                        scoredtok++;
                        ptick(P_SMAX);
                    }
                }
                scored = en;
                if (en == n) break;
                st = en - ctx / 2;
            }
        }
        double el = now() - t0;
        printf("docs %ld tokens %ld bits %.6f bits/token %.6f\n", hi - skip, scoredtok, bits, bits / (scoredtok ? scoredtok : 1));
        printf("time %.3f s  %.2f us/scored-token  %.2f us/forward-token (%ld forwards)\n", el, el * 1e6 / scoredtok, el * 1e6 / fwd, fwd);
        print_prof(fwd, el);
    } else if (!strcmp(argv[a + 1], "gen")) {
        State s; state_init(&s, &m, B, kv16);
        int P = atoi(argv[a + 2]); long N = atol(argv[a + 3]);
        const char *pf = argc > a + 4 ? argv[a + 4] : "data/tok8k/dev.u16";
        uint64_t seed = argc > a + 5 ? strtoull(argv[a + 5], 0, 10) : 12345;
        long nt; uint16_t *toks = read_u16(pf, &nt);
        if (P < 1) P = 1;
        if ((long)P * B > nt) die("prompt file too short");
        long tot = P + N;
        uint16_t *seq = malloc((size_t)B * tot * 2 + 2);
        uint64_t *rng = malloc(B * sizeof(uint64_t));
        int *tk = malloc(B * sizeof(int)), (*ids)[8] = calloc(B, sizeof *ids);
        for (int b = 0; b < B; b++) { memcpy(seq + (size_t)b * tot, toks + (size_t)b * P, P * 2); rng[b] = seed + b; }
        double t0 = now();
        for (long p = 0; p < P; p++) {
            for (int b = 0; b < B; b++) { tk[b] = seq[(size_t)b * tot + p]; if (m.nng) ngram_ids(&m, seq + (size_t)b * tot, p, ids[b]); }
            step(&m, &s, tk, (const int (*)[8])ids, p == P - 1);
        }
        double t1 = now();
        memset(pcyc, 0, sizeof pcyc);
        double lp = 0;
        for (long i = 0; i < N; i++) {
            long p = P + i;
            pstart();
            for (int b = 0; b < B; b++) {
                float *lg = s.logits + (size_t)b * m.V;
                float mx = vmax(lg, m.V);
                double se = expsum(lg, m.V, mx, 1);
                uint64_t r = rng[b]; r ^= r << 13; r ^= r >> 7; r ^= r << 17; rng[b] = r;
                double u = (r >> 11) * (1.0 / 9007199254740992.0) * se, c = 0; int t = m.V - 1;
                for (int v = 0; v < m.V; v++) { c += lg[v]; if (c > u) { t = v; break; } }
                lp += log(lg[t] / se);
                seq[(size_t)b * tot + p] = t; tk[b] = t;
                if (m.nng) ngram_ids(&m, seq + (size_t)b * tot, p, ids[b]);
            }
            ptick(P_SMAX);
            step(&m, &s, tk, (const int (*)[8])ids, 1);
        }
        double t2 = now(), us = (t2 - t1) * 1e6 / ((double)N * B);
        printf("prompt %d tokens x %d streams: %.2f us/token (no head except last)\n", P, B, (t1 - t0) * 1e6 / ((double)P * B));
        printf("gen %ld tokens x %d streams (context %d..%ld, cache cap %d): %.2f us/token = %.3f us/byte @3.848 B/tok; sample ppl %.1f\n",
               N, B, P, P + N, m.ctx, us, us / 3.848, exp(-lp / ((double)N * B + 1e-9)));
        printf("stream0 first tokens:");
        for (long i = 0; i < N && i < 16; i++) printf(" %d", seq[P + i]);
        printf("\n");
        print_prof((double)N * B, t2 - t1);
    } else if (!strcmp(argv[a + 1], "mm")) {
        /* matmul-only microbenchmark: all Linear layers of one token step for B streams */
        int Bm = atoi(argv[a + 2]), reps = argc > a + 3 ? atoi(argv[a + 3]) : 200;
        State s; state_init(&s, &m, Bm, kv16);
        for (int i = 0; i < Bm * m.d; i++) s.xn[i] = s.att[i] = 0.01f * ((i * 7919) % 201 - 100);
        for (int i = 0; i < Bm * 4 * m.d; i++) s.h[i] = 0.01f * ((i * 7919) % 201);
        double tl = 0, th = 0, macs_l = 0, macs_h = (double)m.V * m.d;
        for (int l = 0; l < m.L; l++) macs_l += 12.0 * m.d * m.d;
        for (int r = 0; r < reps + 5; r++) {
            double t0 = now();
            for (int l = 0; l < m.L; l++) {
                const Layer *y = &m.ly[l];
                linear(&y->qkv, s.xn, s.qkv, Bm); linear(&y->o, s.att, s.x, Bm);
                linear(&y->fc, s.xn, s.h + 0, Bm); linear(&y->pr, s.h, s.x, Bm);
            }
            double t1 = now();
            linear(&m.head, s.xn, s.logits, Bm);
            double t2 = now();
            if (r >= 5) { tl += t1 - t0; th += t2 - t1; }
        }
        double n = (double)reps * Bm;
        printf("mm B=%d: layers %.2f us/token (%.1f GMAC/s)  head %.2f us/token (%.1f GMAC/s)\n", Bm,
               tl * 1e6 / n, macs_l * n / tl / 1e9, th * 1e6 / n, macs_h * n / th / 1e9);
    } else die("unknown mode");
    return 0;
}
