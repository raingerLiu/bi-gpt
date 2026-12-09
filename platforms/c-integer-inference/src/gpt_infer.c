/* gpt_infer.c -- single-thread incremental inference for the small GPT of
 * projects/p02-two-level-head/src/train_gpt.py, from a flat binary written by platforms/c-integer-inference/src/export_gpt.py (v2).
 *
 * README / measured protocol
 * --------------------------
 *   cc -O3 -march=native -o tmp/gi platforms/c-integer-inference/src/gpt_infer.c -lm
 *   python platforms/c-integer-inference/src/export_gpt.py RUN --int8 --out RUN.q8.bin        # int8 Linears + heads
 *   python platforms/c-integer-inference/src/gpt_ref_bits.py RUN --docs 49 --skip 1 --threads 1   # python bits
 *   taskset -c 23 gi -populate RUN.f32.bin score data/tok8k/dev.u16 49 1   # exactness
 *   taskset -c 23 gi -populate -ring -kv i8 -c 128 RUN.q8.bin score data/tok8k/dev.u16 49 1
 * Timing = wall time of `score -ring` over dev docs 1..49 (27,017 tokens),
 * one forward + head + count lookups + mixture per token, single thread
 * pinned to CPU 23 (i7-14700F under WSL2, AVX-VNNI), count tables pre-faulted
 * (-populate), int8 weights, int8 KV cache, median of 3 runs; reported per
 * token and per byte at 3.848 bytes/token (dev).  Exactness = `score`
 * without -ring (train_gpt.evaluate windows) vs platforms/c-integer-inference/src/gpt_ref_bits.py.
 * Results (2026-12-08, runs noisy: a 12-thread training job was running),
 * tmp/gpt-LONG1 snapshot of 23:27 (d224 L2 mlp3 heads4 hier128 ngc1-5 mix):
 *   exactness fp32: C 160743.040470 bits vs python 160743.041647 (7e-9 rel)
 *   int8 + int8 KV, evaluate windows: 160763.493560 (+0.013%)
 *   ring ctx 128: 15.19 us/token (median of 15.11 15.19 17.55) = 3.95 us/byte,
 *                 bits 160816.71 (+0.046% vs python windows)
 *   ring ctx 256: 18.37 us/token (median of 16.95 18.37 20.04) = 4.77 us/byte,
 *                 bits 160742.14 (-0.001%)
 *   breakdown at ctx 128 (us): qkv 2.7, attention 3.8, o 1.0, fc 2.7, pr 2.5,
 *     lookups 0.9, count feats/mix 0.6, head_c 0.3, class rows 0.8, misc 0.9
 *
 * Supported: token emb, hashed n-gram input embeddings, RMSNorm/RoPE/causal
 * attention/relu^2 MLP blocks, optional PKM layer, flat head or two-level
 * (class) softmax head, token n-gram count features (tools/build_ngram.c
 * tables, cnt_mode loglin or mix).  Linear weights fp32, int8 per row, or
 * int4 with per-group scales (activations are quantized per vector to int8
 * and multiplied with AVX-VNNI vpdpbusd).  KV cache fp32, fp16 or int8.
 *
 * build: cc -O3 -march=native -o tmp/gi platforms/c-integer-inference/src/gpt_infer.c -lm
 * usage: gpt_infer [opts] MODEL.bin score FILE.u16 [maxdocs] [skipdocs]
 *          score documents exactly like train_gpt.evaluate(): each document
 *          starts at a 0 token, window ctx with stride ctx/2, every window
 *          recomputed from scratch (RoPE positions restart at 0); the head
 *          runs only for scored positions.  With a two-level head only the
 *          class head and the target class's rows are computed.
 *        gpt_infer [opts] MODEL.bin gen PROMPT_TOKENS N [prompt.u16] [seed]
 *          prompt = first PROMPT_TOKENS tokens of prompt.u16 (default
 *          data/tok8k/dev.u16), then sample N tokens from the model's exact
 *          distribution (two-level: class then word; mix: count candidates
 *          with probability lambda).  A full KV cache becomes a ring of ctx
 *          entries (keys keep their absolute RoPE angle).
 *        gpt_infer [opts] MODEL.bin mm B [reps]   matmul-only microbenchmark
 *        gpt_infer [opts] MODEL.bin lookbench FILE.u16 [N]   count-table lookup latency
 * opts:  -p        per-section timing breakdown (rdtsc)
 *        -kv f32|f16|i8   KV cache precision (default f32)
 *        -c N      context (eval window / KV capacity), <= exported ctx
 *        -b B      gen: B independent streams stepped together
 *        -nopf     n-gram lookups done synchronously at step start (no staged prefetch)
 *        -populate mmap the count tables with MAP_POPULATE (pre-fault all pages)
 *        -hugekeys copy key+tot arrays into anonymous 2 MB transparent huge pages
 *                  (~1.7 GB for orders 1-4; tok/cnt stay mmap'ed)
 *        -huge     copy all count tables into huge pages (~8.6 GB for orders 1-4)
 *        (the bucket index always lives in huge pages)
 *        -orders L lookbench: use only these count-table orders, e.g. 2,3
 *        -ring     score: codec-style incremental scoring, one forward per token with
 *                  a KV ring of ctx entries (not identical to evaluate()'s windows)
 *        -ngdir D  directory of the c<C>.{key,tot,tok,cnt} tables (default from export)
 *        -ngidx D  where the bucket index cache files go (default tmp/ngidx)
 *
 * Count tables are mmap'ed read-only (shared page cache); a bucket index
 * (2^b uint32 starts, ~8-16 keys per bucket) is built once from the sorted
 * keys and cached on disk, so a lookup is idx[b] -> a short key scan ->
 * tot/tok/cnt rows.  The lookups for the next token are issued at the start
 * of its forward step in stages with software prefetch and consumed at the head.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#ifndef __AVXVNNI__
#error "needs AVX-VNNI (-march=native on Alder/Raptor Lake)"
#endif

static void die(const char *m) { fprintf(stderr, "error: %s\n", m); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void *zalloc(size_t n) { n = (n + 63) & ~(size_t)63; if (!n) n = 64; void *p = aligned_alloc(64, n); if (!p) die("oom"); memset(p, 0, n); return p; }

/* ---------------- profiling ---------------- */
enum { P_EMB, P_NORM, P_QKV, P_ATTN, P_O, P_FC, P_PR, P_PKM, P_LOOK, P_HEADC, P_HEAD, P_FEAT, P_SMAX, P_N };
static const char *pname[P_N] = {"embed", "norm/quant/misc", "qkv", "attention", "o-proj", "fc+relu2", "pr", "pkm",
                                  "ngram lookup", "head_c", "head (words)", "count feats/mix", "softmax/sample"};
static int prof;
static uint64_t pcyc[P_N], pt0;
static inline void ptick(int k) { if (prof) { uint64_t t = __rdtsc(); pcyc[k] += t - pt0; pt0 = t; } }
static inline void pstart(void) { if (prof) pt0 = __rdtsc(); }

/* ---------------- model ---------------- */
typedef struct {
    int type, out, in, G;    /* type 0 fp32, 1 int8/row, 2 int4/group */
    const float *w;
    const int8_t *qw; const float *sc; const int32_t *rs;   /* int8: rs = 128*rowsum */
    const uint8_t *q4; const float *gs; const float *corr;  /* int4: corr = gs/16 (high-nibble scale) */
} Lin;
typedef struct { int type, rows, cols; const float *w; const int8_t *qw; const float *sc; } Tab;
typedef struct { const float *n1, *n2; Lin qkv, o, fc, pr; } Layer;
typedef struct {
    int V, d, L, H, hd, ctx, nng, ng_rows, ng_dim, ng[8], F;  /* F = MLP hidden size */
    float eps;
    int hierC, hierR, nngc, ngc[8], K, Hc, mix, mintot;
    int pkm_n, pkm_kd, pkm_topk, pkm_h, pkm_layer;
    char ngc_dir[128];
    const float *cos, *sin;
    Tab emb, ngemb[8];
    Lin ngproj[8];
    const float *cw1, *cb1, *cw2, *cb2, *cgw, *cgb, *mgw, *mgb;
    Layer *ly;
    Lin pq; const float *pqn_w, *pqn_b, *pkeys; Tab pval;
    const float *nf;
    Lin head, headc;
    const int32_t *cls_of, *cls_pos, *cls_off, *cls_n;
    int32_t *cls_tok;  /* head row -> token */
    uint8_t *buf;
} Model;

static size_t off, fsz;
static uint8_t *mbuf;
static const void *take(size_t bytes) {
    off = (off + 63) & ~(size_t)63;
    if (off + bytes > fsz) die("truncated model file");
    const void *p = mbuf + off; off += bytes; return p;
}
static void get_lin(Lin *l, int out, int in) {
    const int32_t *h = take(16);
    if (h[1] != out || h[2] != in) die("linear shape mismatch");
    memset(l, 0, sizeof *l);
    l->type = h[0]; l->out = out; l->in = in; l->G = h[3];
    if (l->type == 0) { l->w = take((size_t)out * in * 4); }
    else if (l->type == 1) { l->qw = take((size_t)out * in); l->sc = take((size_t)out * 4); }
    else if (l->type == 2) { l->q4 = take((size_t)out * in / 2); l->gs = take((size_t)out * (in / l->G) * 4); }
    else die("bad linear type");
    int need8 = l->type == 2 ? 4 : 8;
    if (out % need8 || in % 8) die("unsupported linear dims");
    if (l->type == 1 && in % 32) { /* VNNI kernel needs in%32==0: dequantize */
        float *w = zalloc((size_t)out * in * 4);
        for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) w[(size_t)o * in + i] = l->qw[(size_t)o * in + i] * l->sc[o];
        l->w = w; l->type = 0; return;
    }
    if (l->type == 1) {
        int32_t *rs = zalloc((size_t)out * 4);
        for (int o = 0; o < out; o++) { int32_t s = 0; for (int i = 0; i < in; i++) s += l->qw[(size_t)o * in + i]; rs[o] = 128 * s; }
        l->rs = rs;
    } else if (l->type == 2) {
        if (in % 64 || l->G % 32 || (l->G != 32 && l->G % 64)) die("int4: need in%64==0 and group 32 or multiple of 64");
        size_t n = (size_t)out * (in / l->G);
        float *corr = zalloc(n * 4);
        for (size_t i = 0; i < n; i++) corr[i] = l->gs[i] * 0.0625f;
        l->corr = corr;
    }
}
static void get_tab(Tab *t, int rows, int cols) {
    const int32_t *h = take(16);
    if (h[1] != rows || h[2] != cols) die("table shape mismatch");
    t->type = h[0]; t->rows = rows; t->cols = cols;
    if (!t->type) t->w = take((size_t)rows * cols * 4);
    else { t->qw = take((size_t)rows * cols); t->sc = take((size_t)rows * 4); }
}
static void tab_row(const Tab *t, int r, float *out) {
    if (!t->type) memcpy(out, t->w + (size_t)r * t->cols, t->cols * 4);
    else { const int8_t *q = t->qw + (size_t)r * t->cols; float s = t->sc[r]; for (int i = 0; i < t->cols; i++) out[i] = q[i] * s; }
}
static void tab_axpy(const Tab *t, int r, float a, float *y) {
    if (!t->type) { const float *w = t->w + (size_t)r * t->cols; for (int i = 0; i < t->cols; i++) y[i] += a * w[i]; }
    else { const int8_t *q = t->qw + (size_t)r * t->cols; float s = a * t->sc[r]; for (int i = 0; i < t->cols; i++) y[i] += s * q[i]; }
}

static void load(Model *m, const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) die("cannot open model");
    fseek(f, 0, SEEK_END); fsz = ftell(f); fseek(f, 0, SEEK_SET);
    m->buf = mbuf = zalloc(fsz);
    if (fread(m->buf, 1, fsz, f) != fsz) die("read model");
    fclose(f);
    if (memcmp(m->buf, "BIGPT1\0\0", 8)) die("bad magic");
    int32_t h[62]; memcpy(h, m->buf + 8, sizeof h);
    if (h[0] != 2) die("bad version (re-export with platforms/c-integer-inference/src/export_gpt.py)");
    m->V = h[1]; m->d = h[2]; m->L = h[3]; m->H = h[4]; m->ctx = h[5]; m->nng = h[6]; m->ng_rows = h[7]; m->ng_dim = h[8];
    for (int i = 0; i < 8; i++) m->ng[i] = h[9 + i];
    memcpy(&m->eps, &h[17], 4);
    m->hierC = h[18]; m->hierR = h[19]; m->nngc = h[20];
    for (int i = 0; i < 8; i++) m->ngc[i] = h[21 + i];
    m->K = h[29]; m->Hc = h[30]; m->mix = h[31]; m->mintot = h[32];
    m->pkm_n = h[33]; m->pkm_kd = h[34]; m->pkm_topk = h[35]; m->pkm_h = h[36]; m->pkm_layer = h[37];
    m->F = h[38] ? h[38] : 4 * h[2];
    memcpy(m->ngc_dir, m->buf + 256, 127);
    m->hd = m->d / m->H;
    if (m->hd % 8 || m->hd > 128 || m->d % 32 || m->F % 32 || m->nng > 8 || m->nngc > 8 || m->K > 16) die("unsupported dims");
    off = 512;
    int d = m->d, hh = m->hd / 2, O = m->nngc;
    m->cos = take((size_t)m->ctx * hh * 4); m->sin = take((size_t)m->ctx * hh * 4);
    get_tab(&m->emb, m->V, d);
    for (int i = 0; i < m->nng; i++) { get_tab(&m->ngemb[i], m->ng_rows, m->ng_dim); get_lin(&m->ngproj[i], d, m->ng_dim); }
    if (O) {
        m->cw1 = take(O * 3 * m->Hc * 4); m->cb1 = take(O * m->Hc * 4); m->cw2 = take(O * m->Hc * 4); m->cb2 = take(O * 4);
        m->cgw = take((size_t)O * d * 4); m->cgb = take(O * 4);
        if (m->mix) { m->mgw = take((d + 2 * O) * 4); m->mgb = take(4); }
    }
    m->ly = calloc(m->L, sizeof(Layer));
    for (int l = 0; l < m->L; l++) {
        Layer *y = &m->ly[l];
        y->n1 = take(d * 4); get_lin(&y->qkv, 3 * d, d); get_lin(&y->o, d, d);
        y->n2 = take(d * 4); get_lin(&y->fc, m->F, d); get_lin(&y->pr, d, m->F);
    }
    if (m->pkm_n) {
        int kh = m->pkm_kd / 2;
        if (kh % 8 || m->pkm_n % 8 || m->pkm_topk > 64) die("unsupported pkm dims");
        get_lin(&m->pq, m->pkm_h * m->pkm_kd, d);
        m->pqn_w = take(kh * 4); m->pqn_b = take(kh * 4);
        m->pkeys = take((size_t)m->pkm_h * 2 * m->pkm_n * kh * 4);
        get_tab(&m->pval, m->pkm_n * m->pkm_n, d);
    }
    m->nf = take(d * 4);
    if (!m->hierC) get_lin(&m->head, m->V, d);
    else {
        m->cls_of = take(m->V * 4); m->cls_pos = take(m->V * 4);
        m->cls_off = take((m->hierC + 1) * 4); m->cls_n = take(m->hierC * 4);
        get_lin(&m->head, m->hierR, d);
        get_lin(&m->headc, (m->hierC + 7) / 8 * 8, d);
        m->cls_tok = calloc(m->hierR, sizeof(int32_t));
        for (int v = 0; v < m->V; v++) m->cls_tok[m->cls_off[m->cls_of[v]] + m->cls_pos[v]] = v;
    }
}

/* ---------------- kernels ---------------- */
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
static inline __m128 hsum4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    __m256 u = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    return _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
}
static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* Y[b] = W X[b] (X: B x in, Y: B x out); an 8-row block of W is reused from L1 for all streams */
static void mm_f32(const float *W, const float *X, float *Y, int out, int in, int B) {
    for (int o = 0; o < out; o += 8) {
        const float *w = W + (size_t)o * in;
        for (int b = 0; b < B; b++) {
            const float *x = X + (size_t)b * in;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < in; i += 8) {
                __m256 xv = _mm256_loadu_ps(x + i);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 0 * in + i), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 1 * in + i), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 2 * in + i), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 3 * in + i), xv, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 4 * in + i), xv, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 5 * in + i), xv, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 6 * in + i), xv, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 7 * in + i), xv, a7);
            }
            _mm256_storeu_ps(Y + (size_t)b * out + o, hsum8(a0, a1, a2, a3, a4, a5, a6, a7));
        }
    }
}

/* x (n floats, n%32==0) -> u8 = round(x/s)+128, returns s */
static float quant_act(const float *x, uint8_t *q, int n) {
    __m256 mx = _mm256_setzero_ps(), sgn = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < n; i += 8) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sgn, _mm256_loadu_ps(x + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4)); m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
    float m = _mm_cvtss_f32(m4);
    if (m == 0) { memset(q, 128, n); return 1.0f; }
    __m256 inv = _mm256_set1_ps(127.0f / m);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), x80 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 32) {
        __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
        __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), inv));
        __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 16), inv));
        __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 24), inv));
        __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
        p = _mm256_permutevar8x32_epi32(p, perm);
        _mm256_storeu_si256((__m256i *)(q + i), _mm256_xor_si256(p, x80));
    }
    return m / 127.0f;
}

/* int8: 4 rows x NB streams register block */
static inline __attribute__((always_inline)) void blk4(const Lin *l, int o, const uint8_t *XQ, const float *sx, float *Y, int b0, int NB) {
    int in = l->in, out = l->out;
    const int8_t *w = l->qw + (size_t)o * in;
    __m256i acc[4][3];
    for (int r = 0; r < 4; r++) for (int j = 0; j < NB; j++) acc[r][j] = _mm256_setzero_si256();
    for (int i = 0; i < in; i += 32) {
        __m256i xv[3];
        for (int j = 0; j < NB; j++) xv[j] = _mm256_loadu_si256((const __m256i *)(XQ + (size_t)(b0 + j) * in + i));
        for (int r = 0; r < 4; r++) {
            __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)r * in + i));
            for (int j = 0; j < NB; j++) acc[r][j] = _mm256_dpbusd_avx_epi32(acc[r][j], xv[j], wv);
        }
    }
    __m128i rs = _mm_loadu_si128((const __m128i *)(l->rs + o));
    __m128 sc = _mm_loadu_ps(l->sc + o);
    for (int j = 0; j < NB; j++) {
        __m256i u = _mm256_hadd_epi32(_mm256_hadd_epi32(acc[0][j], acc[1][j]), _mm256_hadd_epi32(acc[2][j], acc[3][j]));
        __m128i s = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1)), rs);
        _mm_storeu_ps(Y + (size_t)(b0 + j) * out + o, _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(sc, _mm_set1_ps(sx[b0 + j]))));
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
    __m256 sxv = _mm256_set1_ps(sx[0]);
    for (int o = 0; o < out; o += 8) {
        const int8_t *w = l->qw + (size_t)o * in;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = 0; i < in; i += 32) {
            __m256i xv = _mm256_loadu_si256((const __m256i *)(XQ + i));
#define DP(r) a##r = _mm256_dpbusd_avx_epi32(a##r, xv, _mm256_loadu_si256((const __m256i *)(w + r * in + i)))
            DP(0); DP(1); DP(2); DP(3); DP(4); DP(5); DP(6); DP(7);
#undef DP
        }
        __m256i s = _mm256_sub_epi32(hsum8i(a0, a1, a2, a3, a4, a5, a6, a7), _mm256_loadu_si256((const __m256i *)(l->rs + o)));
        _mm256_storeu_ps(Y + o, _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(_mm256_loadu_ps(l->sc + o), sxv)));
    }
}

/* int4 (group G), 4 rows per block.  Nibbles u = q+8 are used directly as the
 * unsigned vpdpbusd operand (no table lookup) with signed int8 activations;
 * sum q*x = sum u*x - 8 * sum_group x (group sums precomputed per vector). */
/* G >= 64: CPG chunks of 64 per group (compile-time constant when inlined) */
static inline __attribute__((always_inline)) void q4_groups(const uint8_t *w0, const uint8_t *xq, const float *gs, int in, int ng, const int CPG,
                                                             __m256 *F0, __m256 *F1, __m256 *F2, __m256 *F3) {
    const __m256i mlo = _mm256_set1_epi8(0x0F), x80 = _mm256_set1_epi8((char)0x80);
    __m256 f0 = *F0, f1 = *F1, f2 = *F2, f3 = *F3;
    const size_t rs = in / 2;
    for (int g = 0; g < ng; g++) {
        __m256i l0 = _mm256_setzero_si256(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
        for (int kk = 0; kk < CPG; kk++) {
            int k = g * CPG + kk;
            __m256i xl = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(xq + 64 * k)), x80);
            __m256i xh = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(xq + 64 * k + 32)), x80);
/* high nibble used in place (16*u, no shift); the sum is divided by 16 exactly (>>4) */
#define RG(r) { __m256i v = _mm256_loadu_si256((const __m256i *)(w0 + r * rs + 32 * k)); \
                l##r = _mm256_dpbusd_avx_epi32(l##r, _mm256_and_si256(v, mlo), xl); \
                h##r = _mm256_dpbusd_avx_epi32(h##r, _mm256_andnot_si256(mlo, v), xh); }
            RG(0) RG(1) RG(2) RG(3)
#undef RG
        }
        h0 = _mm256_srai_epi32(h0, 4); h1 = _mm256_srai_epi32(h1, 4); h2 = _mm256_srai_epi32(h2, 4); h3 = _mm256_srai_epi32(h3, 4);
        f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(l0, h0)), _mm256_broadcast_ss(gs + 0 * ng + g), f0);
        f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(l1, h1)), _mm256_broadcast_ss(gs + 1 * ng + g), f1);
        f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(l2, h2)), _mm256_broadcast_ss(gs + 2 * ng + g), f2);
        f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(l3, h3)), _mm256_broadcast_ss(gs + 3 * ng + g), f3);
    }
    *F0 = f0; *F1 = f1; *F2 = f2; *F3 = f3;
}

static float gsum[1 << 16];
static void mm_q4(const Lin *l, const uint8_t *XQ, const float *sx, float *Y, int B) {
    int in = l->in, out = l->out, G = l->G, ng = in / G, cpg = G / 64, nk = in / 64;
    const __m256i mlo = _mm256_set1_epi8(0x0F), x80 = _mm256_set1_epi8((char)0x80);
    if ((size_t)B * ng > sizeof gsum / sizeof gsum[0]) die("gsum overflow");
    for (int b = 0; b < B; b++)   /* 8 * group sums of the signed activations */
        for (int g = 0; g < ng; g++) {
            __m256i acc = _mm256_setzero_si256();
            for (int i = g * G; i < (g + 1) * G; i += 32)
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(XQ + (size_t)b * in + i)), _mm256_setzero_si256()));
            int64_t t[4]; _mm256_storeu_si256((__m256i *)t, acc);
            gsum[b * ng + g] = 8.0f * (float)(t[0] + t[1] + t[2] + t[3] - 128LL * G);
        }
    for (int o = 0; o < out; o += 4) {
        const uint8_t *w0 = l->q4 + (size_t)o * (in / 2);
        const float *gs = l->gs + (size_t)o * ng;
        for (int b = 0; b < B; b++) {
            const uint8_t *xq = XQ + (size_t)b * in;
            __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
            if (G == 32) {
                for (int k = 0; k < nk; k++) {
                    __m256i xl = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(xq + 64 * k)), x80);
                    __m256i xh = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(xq + 64 * k + 32)), x80);
#define R32(r) { __m256i v = _mm256_loadu_si256((const __m256i *)(w0 + (size_t)r * (in / 2) + 32 * k)); \
                 __m256i dl = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(v, mlo), xl); \
                 __m256i dh = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(v, 4), mlo), xh); \
                 f##r = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dl), _mm256_broadcast_ss(gs + r * ng + 2 * k), f##r); \
                 f##r = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dh), _mm256_broadcast_ss(gs + r * ng + 2 * k + 1), f##r); }
                    R32(0) R32(1) R32(2) R32(3)
#undef R32
                }
            } else if (cpg == 1) q4_groups(w0, xq, gs, in, ng, 1, &f0, &f1, &f2, &f3);
            else if (cpg == 2) q4_groups(w0, xq, gs, in, ng, 2, &f0, &f1, &f2, &f3);
            else if (cpg == 4) q4_groups(w0, xq, gs, in, ng, 4, &f0, &f1, &f2, &f3);
            else q4_groups(w0, xq, gs, in, ng, cpg, &f0, &f1, &f2, &f3);
            float c[4];
            for (int r = 0; r < 4; r++) { float t = 0; for (int g = 0; g < ng; g++) t += gs[r * ng + g] * gsum[b * ng + g]; c[r] = t; }
            __m128 s = _mm_sub_ps(hsum4(f0, f1, f2, f3), _mm_loadu_ps(c));
            _mm_storeu_ps(Y + (size_t)b * out + o, _mm_mul_ps(s, _mm_set1_ps(sx[b])));
        }
    }
}

static uint8_t *qbuf; /* B x maxdim quantized activations */
static float qs[1024];
static void linear(const Lin *l, const float *X, float *Y, int B) {
    if (l->type == 0) { mm_f32(l->w, X, Y, l->out, l->in, B); return; }
    for (int b = 0; b < B; b++) qs[b] = quant_act(X + (size_t)b * l->in, qbuf + (size_t)b * l->in, l->in);
    if (l->type == 1) mm_q8(l, qbuf, qs, Y, B); else mm_q4(l, qbuf, qs, Y, B);
}
/* rows [r0, r0+n) of l as a Linear (n%8==0) */
static Lin lin_rows(const Lin *l, int r0, int n) {
    Lin s = *l; s.out = n;
    if (l->type == 0) s.w = l->w + (size_t)r0 * l->in;
    else if (l->type == 1) { s.qw = l->qw + (size_t)r0 * l->in; s.sc = l->sc + r0; s.rs = l->rs + r0; }
    else die("int4 head not supported");
    return s;
}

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
static double logsumexp(float *p, int n) { float mx = vmax(p, n); return mx + log(expsum(p, n, mx, 0)); }

static void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) { __m256 v = _mm256_loadu_ps(x + i); s = _mm256_fmadd_ps(v, v, s); }
    float r = 1.0f / sqrtf(hsum(s) / n + eps);
    __m256 rv = _mm256_set1_ps(r);
    for (int i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), rv), _mm256_loadu_ps(w + i)));
}
static void vadd(float *x, const float *y, int n) {
    for (int i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
}

/* ---------------- n-gram count tables ---------------- */
typedef struct {
    int c, bits; long M;
    const uint64_t *key; const uint32_t *tot; const uint16_t *tok; const uint32_t *cnt;
    const uint32_t *idx; /* 2^bits + 1 bucket starts */
} NGT;
static NGT ngt[8];
static int nopf, populate, ring, hugecopy;

static void *huge_alloc(size_t n) {
    n = (n + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
    void *p = mmap(0, n ? n : (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die("mmap anon");
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}
static const void *map_file2(const char *path, size_t *sz, int huge);
static const void *map_file(const char *path, size_t *sz) { return map_file2(path, sz, hugecopy >= 2); }
static const void *map_file2(const char *path, size_t *sz, int huge) {
    int fd = open(path, O_RDONLY); if (fd < 0) { fprintf(stderr, "%s: %s\n", path, strerror(errno)); exit(1); }
    struct stat st; fstat(fd, &st); *sz = st.st_size;
    if (huge) { /* private copy in anonymous memory backed by 2 MB transparent huge pages */
        uint8_t *p = huge_alloc(st.st_size);
        for (size_t o = 0; o < (size_t)st.st_size;) { ssize_t r = pread(fd, p + o, (size_t)st.st_size - o > (64u << 20) ? (64u << 20) : (size_t)st.st_size - o, o); if (r <= 0) die("read table"); o += r; }
        close(fd);
        return p;
    }
    void *p = mmap(0, st.st_size ? st.st_size : 1, PROT_READ, MAP_SHARED | (populate ? MAP_POPULATE : 0), fd, 0);
    if (p == MAP_FAILED) die("mmap");
    close(fd);
    madvise(p, st.st_size, MADV_RANDOM);
    return p;
}
static void ngt_open(const Model *m, const char *dir, const char *idxdir) {
    char path[1024];
    for (int o = 0; o < m->nngc; o++) {
        NGT *t = &ngt[o]; size_t sz;
        t->c = m->ngc[o];
        snprintf(path, sizeof path, "%s/c%d.key", dir, t->c); t->key = map_file2(path, &sz, hugecopy >= 1); t->M = sz / 8;
        snprintf(path, sizeof path, "%s/c%d.tot", dir, t->c); t->tot = map_file2(path, &sz, hugecopy >= 1);
        snprintf(path, sizeof path, "%s/c%d.tok", dir, t->c); t->tok = map_file(path, &sz);
        if ((long)(sz / 2) != t->M * m->K) die("tok table size mismatch");
        snprintf(path, sizeof path, "%s/c%d.cnt", dir, t->c); t->cnt = map_file(path, &sz);
        int bits = 4; while (bits < 30 && (1L << (bits + 1)) * 8 <= t->M) bits++;
        t->bits = bits;
        size_t nb = ((size_t)1 << bits) + 1;
        mkdir(idxdir, 0775);
        snprintf(path, sizeof path, "%s/c%d_M%ld_b%d.idx", idxdir, t->c, t->M, bits);
        FILE *f = fopen(path, "rb");
        uint32_t *idx = huge_alloc(nb * 4);
        uint64_t chk[2] = {0, 0};
        if (f && fread(chk, 8, 2, f) == 2 && t->M > 0 && chk[0] == t->key[0] && chk[1] == t->key[t->M - 1] && fread(idx, 4, nb, f) == nb) {
            fclose(f);
        } else {
            if (f) fclose(f);
            double t0 = now();
            madvise((void *)t->key, t->M * 8, MADV_SEQUENTIAL);
            size_t j = 0;
            for (size_t b = 0; b < nb - 1; b++) {
                idx[b] = j;
                while (j < (size_t)t->M && (t->key[j] >> (48 - bits)) == b) j++;
            }
            idx[nb - 1] = j;
            if (j != (size_t)t->M) die("keys not sorted / not 48-bit");
            madvise((void *)t->key, t->M * 8, MADV_RANDOM);
            if (t->M) { chk[0] = t->key[0]; chk[1] = t->key[t->M - 1]; }
            f = fopen(path, "wb");
            if (f) { fwrite(chk, 8, 2, f); fwrite(idx, 4, nb, f); fclose(f); }
            fprintf(stderr, "built bucket index c%d (M=%ld, 2^%d buckets) in %.1fs -> %s\n", t->c, t->M, bits, now() - t0, path);
        }
        t->idx = idx;
    }
}
static inline uint64_t ctx_hash48(const uint16_t *hist, long p, int c) {
    uint64_t h = (uint64_t)c * 0x9E3779B97F4A7C15ull;
    for (int j = 0; j < c; j++) { long q = p - c + 1 + j; uint64_t t = q >= 0 ? hist[q] : 0; h = (h ^ (t + 1)) * 0x100000001b3ull; }
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
    return h >> 16;
}

/* ---------------- state: B streams ---------------- */
typedef struct {
    int B, kvt, cap;   /* kvt 0 f32, 1 f16, 2 i8 */
    float *x, *xn, *qkv, *att, *h, *tmp, *logits, *pk; /* [B][dim] */
    float *sc, *cs, *sn;
    void *kc, *vc; float *ks, *vs;  /* [B][L][H][cap][hd]; i8 scales [B][L][H][cap] */
    int32_t *ksum; int capP;         /* i8: key sums; V stored transposed [B][L][H][hd][capP] */
    uint8_t *pq;
    int *n; long *pos;
    /* n-gram features per stream */
    uint64_t (*nh)[8]; long (*ni)[8];
    int (*ftok)[128]; float (*fcnt)[128], (*ftot)[8];
} State;

static void state_init(State *s, const Model *m, int B, int kvt, int cap) {
    int d = m->d;
    s->B = B; s->kvt = kvt; s->cap = cap;
    int vmax_ = m->hierC ? (m->hierR > 256 ? 256 : m->hierR) : m->V;
    if (m->hierC) { vmax_ = 0; for (int c = 0; c < m->hierC; c++) { int r = m->cls_off[c + 1] - m->cls_off[c]; if (r > vmax_) vmax_ = r; } if (m->hierC + 8 > vmax_) vmax_ = m->hierC + 8; }
    s->x = zalloc((size_t)B * d * 4); s->xn = zalloc((size_t)B * d * 4); s->qkv = zalloc((size_t)B * 3 * d * 4);
    s->att = zalloc((size_t)B * d * 4); s->h = zalloc((size_t)B * m->F * 4); s->tmp = zalloc((size_t)B * (d + m->ng_dim) * 4);
    s->logits = zalloc((size_t)B * (vmax_ + 8) * 4);
    s->pk = zalloc((size_t)B * (m->pkm_h * m->pkm_kd + 8) * 4);
    s->sc = zalloc((cap + 64 + 2 * m->pkm_n) * 4); s->cs = zalloc(m->hd * 2); s->sn = zalloc(m->hd * 2);
    size_t nkv = (size_t)B * m->L * m->H * cap * m->hd;
    int es = kvt == 0 ? 4 : kvt == 1 ? 2 : 1;
    s->kc = zalloc(nkv * es); s->vc = zalloc(nkv * es);
    s->capP = (cap + 31) & ~31;
    if (kvt == 2) {
        s->ks = zalloc((size_t)B * m->L * m->H * cap * 4); s->vs = zalloc((size_t)B * m->L * m->H * cap * 4);
        s->ksum = zalloc((size_t)B * m->L * m->H * cap * 4);
        free(s->vc); s->vc = zalloc((size_t)B * m->L * m->H * m->hd * s->capP);
        free(s->kc); s->kc = zalloc((size_t)B * m->L * m->H * cap * ((m->hd + 31) & ~31));
        s->pq = zalloc(s->capP + 64);
    }
    qbuf = zalloc((size_t)B * (m->F > d ? m->F : d) + 64);
    s->n = calloc(B, sizeof(int)); s->pos = calloc(B, sizeof(long));
    s->nh = calloc(B, sizeof *s->nh); s->ni = calloc(B, sizeof *s->ni);
    s->ftok = calloc(B, sizeof *s->ftok); s->fcnt = calloc(B, sizeof *s->fcnt); s->ftot = calloc(B, sizeof *s->ftot);
}

/* staged lookup: 0 hash + prefetch bucket, 1 read bucket + prefetch keys,
 * 2 scan keys + prefetch rows, 3 read features */
static void ngc_stage(const Model *m, State *s, int b, int stage, const uint16_t *hist, long p) {
    for (int o = 0; o < m->nngc; o++) {
        NGT *t = &ngt[o];
        if (stage == 0) {
            uint64_t h = ctx_hash48(hist, p, t->c); s->nh[b][o] = h;
            _mm_prefetch((const char *)(t->idx + (h >> (48 - t->bits))), _MM_HINT_T0);
        } else if (stage == 1) {
            size_t bk = s->nh[b][o] >> (48 - t->bits);
            uint32_t lo = t->idx[bk], hi = t->idx[bk + 1];
            s->ni[b][o] = ((long)lo << 32) | hi;
            if (lo < hi) { _mm_prefetch((const char *)(t->key + lo), _MM_HINT_T0); _mm_prefetch((const char *)(t->key + hi - 1), _MM_HINT_T0); }
        } else if (stage == 2) {
            uint32_t lo = s->ni[b][o] >> 32, hi = (uint32_t)s->ni[b][o]; uint64_t h = s->nh[b][o];
            long f = -1;
            for (uint32_t i = lo; i < hi; i++) { uint64_t k = t->key[i]; if (k >= h) { if (k == h) f = i; break; } }
            s->ni[b][o] = f;
            if (f >= 0) {
                _mm_prefetch((const char *)(t->tot + f), _MM_HINT_T0);
                _mm_prefetch((const char *)(t->tok + f * m->K), _MM_HINT_T0);
                _mm_prefetch((const char *)(t->cnt + f * m->K), _MM_HINT_T0);
                _mm_prefetch((const char *)(t->cnt + f * m->K + m->K - 1), _MM_HINT_T0);
            }
        } else {
            long f = s->ni[b][o]; int K = m->K;
            uint32_t tt = f >= 0 ? t->tot[f] : 0;
            int ok = f >= 0 && tt >= (uint32_t)m->mintot;
            s->ftot[b][o] = ok ? (float)tt : 0;
            for (int k = 0; k < K; k++) {
                s->ftok[b][o * K + k] = f >= 0 ? t->tok[f * K + k] : 0;
                s->fcnt[b][o * K + k] = ok ? (float)t->cnt[f * K + k] : 0;
            }
        }
    }
}

static void rope(float *v, const float *c, const float *sn, int hd) {
    for (int i = 0; i < hd / 2; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c[i] - b * sn[i]; v[2 * i + 1] = a * sn[i] + b * c[i];
    }
}
static inline __m256 ldkv(const void *p, size_t i, int kvt) {
    if (kvt == 0) return _mm256_loadu_ps((const float *)p + i);
    if (kvt == 1) return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((const uint16_t *)p + i)));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)((const int8_t *)p + i))));
}
static void kv_store(void *dst, float *scl, size_t so, size_t si, const float *v, int hd, int kvt) {
    if (kvt == 0) memcpy((float *)dst + so, v, hd * 4);
    else if (kvt == 1) for (int i = 0; i < hd; i += 8) _mm_storeu_si128((__m128i *)((uint16_t *)dst + so + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), 0));
    else {
        float mx = 0; for (int i = 0; i < hd; i++) mx = fmaxf(mx, fabsf(v[i]));
        float s = mx > 0 ? mx / 127.0f : 1.0f, inv = 1.0f / s;
        for (int i = 0; i < hd; i++) ((int8_t *)dst)[so + i] = (int8_t)lrintf(v[i] * inv);
        scl[si] = s;
    }
}

/* int8 KV with AVX-VNNI: q (u8+128) . K (s8) for the scores; softmax weights
 * (times the per-token V scale) quantized to u8 and dotted with transposed V (s8). */
static void attention_i8(const Model *m, State *s, int l, int b, const float *cs, const float *sn) {
    int d = m->d, hd = m->hd, H = m->H, cap = s->cap, capP = s->capP, hdP = (hd + 31) & ~31;  /* K rows padded to 32 */
    long pos = s->pos[b];
    int slot = pos % cap, n = s->n[b] < cap ? s->n[b] + 1 : cap, nP = (n + 31) & ~31;
    const float scale = 1.0f / sqrtf((float)hd);
    float *qkv = s->qkv + (size_t)b * 3 * d, *att = s->att + (size_t)b * d;
    uint8_t qu[128] __attribute__((aligned(32)));
    for (int h = 0; h < H; h++) {
        float *q = qkv + h * hd, *k = qkv + d + h * hd, *v = qkv + 2 * d + h * hd;
        rope(q, cs, sn, hd); rope(k, cs, sn, hd);
        size_t hb = (((size_t)b * m->L + l) * H + h) * cap;
        int8_t *K = (int8_t *)s->kc + hb * hdP, *Vt = (int8_t *)s->vc + (((size_t)b * m->L + l) * H + h) * hd * capP;
        float *ks = s->ks + hb, *vs = s->vs + hb; int32_t *ksum = s->ksum + hb;
        { /* store k (row) and v (column of Vt): u8 quantization then xor back to s8 */
            uint8_t tq[128] __attribute__((aligned(32)));
            float tf[128] __attribute__((aligned(32)));
            memset(tf, 0, sizeof tf); memcpy(tf, k, hd * 4);
            float sk = quant_act(tf, tq, hdP);
            int32_t sum = 0;
            for (int i = 0; i < hdP; i++) { int8_t t8 = (int8_t)(tq[i] ^ 0x80); K[(size_t)slot * hdP + i] = t8; sum += t8; }
            memcpy(tf, v, hd * 4);
            float sv = quant_act(tf, tq, hdP);
            for (int i = 0; i < hd; i++) Vt[(size_t)i * capP + slot] = (int8_t)(tq[i] ^ 0x80);
            ks[slot] = sk; vs[slot] = sv; ksum[slot] = 128 * sum;
        }
        float sq;
        { float tf[128] __attribute__((aligned(32))); memset(tf, 0, sizeof tf); memcpy(tf, q, hd * 4); sq = quant_act(tf, qu, hdP) * scale; }
        float *sc = s->sc; int t = 0;
        for (; t + 8 <= n; t += 8) {
            const int8_t *kk = K + (size_t)t * hdP;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < hdP; i += 32) {
                __m256i qv = _mm256_loadu_si256((const __m256i *)(qu + i));
#define DK(r) a##r = _mm256_dpbusd_avx_epi32(a##r, qv, _mm256_loadu_si256((const __m256i *)(kk + r * hdP + i)))
                DK(0); DK(1); DK(2); DK(3); DK(4); DK(5); DK(6); DK(7);
#undef DK
            }
            __m256i dt = _mm256_sub_epi32(hsum8i(a0, a1, a2, a3, a4, a5, a6, a7), _mm256_loadu_si256((const __m256i *)(ksum + t)));
            _mm256_storeu_ps(sc + t, _mm256_mul_ps(_mm256_cvtepi32_ps(dt), _mm256_mul_ps(_mm256_loadu_ps(ks + t), _mm256_set1_ps(sq))));
        }
        for (; t < n; t++) {
            int32_t acc = 0; const int8_t *kk = K + (size_t)t * hdP;
            for (int i = 0; i < hdP; i++) acc += (int)qu[i] * kk[i];
            sc[t] = (float)(acc - ksum[t]) * ks[t] * sq;
        }
        float mx = vmax(sc, n);
        double z = expsum(sc, n, mx, 1);
        __m256 pmv = _mm256_setzero_ps();
        for (t = 0; t + 8 <= n; t += 8) { __m256 w = _mm256_mul_ps(_mm256_loadu_ps(sc + t), _mm256_loadu_ps(vs + t)); _mm256_storeu_ps(sc + t, w); pmv = _mm256_max_ps(pmv, w); }
        float pm = 0, pr8[8]; _mm256_storeu_ps(pr8, pmv);
        for (int i = 0; i < 8; i++) pm = fmaxf(pm, pr8[i]);
        for (; t < n; t++) { sc[t] *= vs[t]; pm = fmaxf(pm, sc[t]); }
        for (t = n; t < nP; t++) sc[t] = 0;
        __m256 ipv = _mm256_set1_ps(255.0f / pm);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (t = 0; t < nP; t += 32) {
            __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sc + t), ipv));
            __m256i b2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sc + t + 8), ipv));
            __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sc + t + 16), ipv));
            __m256i e = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sc + t + 24), ipv));
            __m256i pk = _mm256_packus_epi16(_mm256_packs_epi32(a, b2), _mm256_packs_epi32(c, e));
            _mm256_storeu_si256((__m256i *)(s->pq + t), _mm256_permutevar8x32_epi32(pk, perm));
        }
        float osc = (float)(pm / 255.0 / z);
        for (int j = 0; j < hd; j += 8) {
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            const int8_t *vr = Vt + (size_t)j * capP;
            for (int i = 0; i < nP; i += 32) {
                __m256i pv = _mm256_loadu_si256((const __m256i *)(s->pq + i));
#define DV(r) a##r = _mm256_dpbusd_avx_epi32(a##r, pv, _mm256_loadu_si256((const __m256i *)(vr + (size_t)r * capP + i)))
                DV(0); DV(1); DV(2); DV(3); DV(4); DV(5); DV(6); DV(7);
#undef DV
            }
            _mm256_storeu_ps(att + h * hd + j, _mm256_mul_ps(_mm256_cvtepi32_ps(hsum8i(a0, a1, a2, a3, a4, a5, a6, a7)), _mm256_set1_ps(osc)));
        }
    }
}

static void attention(const Model *m, State *s, int l, int b) {
    int d = m->d, hd = m->hd, H = m->H, cap = s->cap, hh = hd / 2, kvt = s->kvt, nv = hd / 8;
    long pos = s->pos[b];
    const float *cs, *sn;
    if (pos < m->ctx) { cs = m->cos + pos * hh; sn = m->sin + pos * hh; }
    else {
        for (int i = 0; i < hh; i++) {
            float inv = 1.0f / powf(10000.0f, (float)(2 * i) / hd);
            double t = (double)pos * inv; s->cs[i] = (float)cos(t); s->sn[i] = (float)sin(t);
        }
        cs = s->cs; sn = s->sn;
    }
    if (kvt == 2) { attention_i8(m, s, l, b, cs, sn); return; }
    int slot = pos % cap, n = s->n[b] < cap ? s->n[b] + 1 : cap;
    const float scale = 1.0f / sqrtf((float)hd);
    float *qkv = s->qkv + (size_t)b * 3 * d, *att = s->att + (size_t)b * d;
    for (int h = 0; h < H; h++) {
        float *q = qkv + h * hd, *k = qkv + d + h * hd, *v = qkv + 2 * d + h * hd;
        rope(q, cs, sn, hd); rope(k, cs, sn, hd);
        size_t hb = (((size_t)b * m->L + l) * H + h) * cap, base = hb * hd;
        void *K = s->kc, *Vc = s->vc;
        kv_store(K, s->ks, base + (size_t)slot * hd, hb + slot, k, hd, kvt);
        kv_store(Vc, s->vs, base + (size_t)slot * hd, hb + slot, v, hd, kvt);
        float *sc = s->sc; int t = 0;
        for (; t + 8 <= n; t += 8) {
            size_t kk = base + (size_t)t * hd;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < hd; i += 8) {
                __m256 qv = _mm256_loadu_ps(q + i);
                a0 = _mm256_fmadd_ps(ldkv(K, kk + 0 * hd + i, kvt), qv, a0);
                a1 = _mm256_fmadd_ps(ldkv(K, kk + 1 * hd + i, kvt), qv, a1);
                a2 = _mm256_fmadd_ps(ldkv(K, kk + 2 * hd + i, kvt), qv, a2);
                a3 = _mm256_fmadd_ps(ldkv(K, kk + 3 * hd + i, kvt), qv, a3);
                a4 = _mm256_fmadd_ps(ldkv(K, kk + 4 * hd + i, kvt), qv, a4);
                a5 = _mm256_fmadd_ps(ldkv(K, kk + 5 * hd + i, kvt), qv, a5);
                a6 = _mm256_fmadd_ps(ldkv(K, kk + 6 * hd + i, kvt), qv, a6);
                a7 = _mm256_fmadd_ps(ldkv(K, kk + 7 * hd + i, kvt), qv, a7);
            }
            __m256 r = _mm256_mul_ps(hsum8(a0, a1, a2, a3, a4, a5, a6, a7), _mm256_set1_ps(scale));
            if (kvt == 2) r = _mm256_mul_ps(r, _mm256_loadu_ps(s->ks + hb + t));
            _mm256_storeu_ps(sc + t, r);
        }
        for (; t < n; t++) {
            size_t kk = base + (size_t)t * hd; __m256 a = _mm256_setzero_ps();
            for (int i = 0; i < hd; i += 8) a = _mm256_fmadd_ps(ldkv(K, kk + i, kvt), _mm256_loadu_ps(q + i), a);
            sc[t] = hsum(a) * scale * (kvt == 2 ? s->ks[hb + t] : 1.0f);
        }
        float mx = vmax(sc, n);
        float inv = (float)(1.0 / expsum(sc, n, mx, 1));
        if (kvt == 2) for (t = 0; t < n; t++) sc[t] *= s->vs[hb + t];
        __m256 o[16];
        for (int i = 0; i < nv; i++) o[i] = _mm256_setzero_ps();
        for (t = 0; t < n; t++) {
            __m256 p = _mm256_set1_ps(sc[t]); size_t vv = base + (size_t)t * hd;
            for (int i = 0; i < nv; i++) o[i] = _mm256_fmadd_ps(p, ldkv(Vc, vv + 8 * i, kvt), o[i]);
        }
        __m256 iv = _mm256_set1_ps(inv);
        for (int i = 0; i < nv; i++) _mm256_storeu_ps(att + h * hd + 8 * i, _mm256_mul_ps(o[i], iv));
    }
}

/* PKM: x += sum_heads sum_topk softmax(score) * values[idx] */
static void pkm(const Model *m, State *s) {
    int d = m->d, kd = m->pkm_kd, kh = kd / 2, n = m->pkm_n, k = m->pkm_topk, B = s->B;
    linear(&m->pq, s->x, s->pk, B);
    for (int b = 0; b < B; b++) {
        float *x = s->x + (size_t)b * d;
        for (int h = 0; h < m->pkm_h; h++) {
            float tops[2][64]; int topi[2][64];
            for (int p = 0; p < 2; p++) {
                float *q = s->pk + (size_t)b * m->pkm_h * kd + h * kd + p * kh, qn[256];
                double mu = 0, var = 0;
                for (int i = 0; i < kh; i++) mu += q[i];
                mu /= kh;
                for (int i = 0; i < kh; i++) var += (q[i] - mu) * (q[i] - mu);
                var /= kh;
                float rs = (float)(1.0 / sqrt(var + 1e-5));
                for (int i = 0; i < kh; i++) qn[i] = (float)(q[i] - mu) * rs * m->pqn_w[i] + m->pqn_b[i];
                float *sc = s->sc;
                mm_f32(m->pkeys + ((size_t)h * 2 + p) * n * kh, qn, sc, n, kh, 1);
                int cnt = 0;   /* insertion top-k, descending */
                for (int j = 0; j < n; j++) {
                    float v = sc[j];
                    if (cnt == k && v <= tops[p][k - 1]) continue;
                    int r = cnt < k ? cnt++ : k - 1;
                    while (r > 0 && tops[p][r - 1] < v) { tops[p][r] = tops[p][r - 1]; topi[p][r] = topi[p][r - 1]; r--; }
                    tops[p][r] = v; topi[p][r] = j;
                }
            }
            /* top-k of all sums; pair (i,j) can only be in the top k if (i+1)(j+1) <= k */
            float bs[64]; int bi[64], cnt = 0;
            for (int i = 0; i < k; i++)
                for (int j = 0; (i + 1) * (j + 1) <= k; j++) {
                    float v = tops[0][i] + tops[1][j];
                    if (cnt == k && v <= bs[k - 1]) continue;
                    int r = cnt < k ? cnt++ : k - 1;
                    while (r > 0 && bs[r - 1] < v) { bs[r] = bs[r - 1]; bi[r] = bi[r - 1]; r--; }
                    bs[r] = v; bi[r] = topi[0][i] * n + topi[1][j];
                }
            double z = 0; float w[64];
            for (int i = 0; i < k; i++) { w[i] = expf(bs[i] - bs[0]); z += w[i]; }
            for (int i = 0; i < k; i++) tab_axpy(&m->pval, bi[i], (float)(w[i] / z), x);
        }
    }
}

/* one token per stream; hist[b]/hp[b] = token history and index of the
 * current token (for hashed n-grams and count lookups) */
static void step(const Model *m, State *s, const int *tok, const uint16_t *const *hist, const long *hp, int want_head) {
    int d = m->d, B = s->B, look = m->nngc > 0;
    pstart();
    if (look) {
        for (int b = 0; b < B; b++) ngc_stage(m, s, b, 0, hist[b], hp[b]);
        if (nopf) for (int st = 1; st < 4; st++) for (int b = 0; b < B; b++) ngc_stage(m, s, b, st, hist[b], hp[b]);
        ptick(P_LOOK);
    }
    for (int b = 0; b < B; b++) {
        float *x = s->x + (size_t)b * d;
        tab_row(&m->emb, tok[b], x);
        for (int i = 0; i < m->nng; i++) {
            int n = m->ng[i]; uint64_t h = 0;
            for (int j = 0; j < n; j++) { long q = hp[b] - (n - 1) + j; h = h * 8209u + (q >= 0 ? hist[b][q] : 0); }
            h = h * (uint64_t)(-7046029254386353131LL) + (uint64_t)n * 1000003u;
            int id = (int)(((int64_t)h >> 23) & (m->ng_rows - 1));
            float *e = s->tmp + (size_t)b * (d + m->ng_dim), *pj = e + m->ng_dim;
            tab_row(&m->ngemb[i], id, e);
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
        if (look && !nopf && l == 0) { for (int b = 0; b < B; b++) ngc_stage(m, s, b, 1, hist[b], hp[b]); ptick(P_LOOK); }
        for (int b = 0; b < B; b++) attention(m, s, l, b);
        ptick(P_ATTN);
        linear(&y->o, s->att, s->xn, B);
        vadd(s->x, s->xn, B * d);
        ptick(P_O);
        for (int b = 0; b < B; b++) rmsnorm(s->x + (size_t)b * d, y->n2, s->xn + (size_t)b * d, d, m->eps);
        ptick(P_NORM);
        linear(&y->fc, s->xn, s->h, B);
        __m256 z = _mm256_setzero_ps();
        for (int i = 0; i < B * m->F; i += 8) { __m256 v = _mm256_max_ps(_mm256_loadu_ps(s->h + i), z); _mm256_storeu_ps(s->h + i, _mm256_mul_ps(v, v)); }
        ptick(P_FC);
        if (look && !nopf && l == 0) { for (int b = 0; b < B; b++) ngc_stage(m, s, b, 2, hist[b], hp[b]); ptick(P_LOOK); }
        linear(&y->pr, s->h, s->xn, B);
        vadd(s->x, s->xn, B * d);
        ptick(P_PR);
        if (m->pkm_n && l == m->pkm_layer) { pkm(m, s); ptick(P_PKM); }
    }
    for (int b = 0; b < B; b++) { if (s->n[b] < s->cap) s->n[b]++; s->pos[b]++; }
    if (look && !nopf) { for (int b = 0; b < B; b++) ngc_stage(m, s, b, 3, hist[b], hp[b]); ptick(P_LOOK); }
    if (want_head) {
        for (int b = 0; b < B; b++) rmsnorm(s->x + (size_t)b * d, m->nf, s->xn + (size_t)b * d, d, m->eps);
        ptick(P_NORM);
        if (!m->hierC) { linear(&m->head, s->xn, s->logits, B); ptick(P_HEAD); }
    }
}

/* ---------------- output distribution ---------------- */
typedef struct { double lam; int nc; int ctok[128]; double cp[128]; } Mix;

/* count-feature MLP for stream b: bias b[o*K+k]; for mix also lambda and candidate probs */
static void count_feats(const Model *m, const State *s, int b, float *bias, Mix *mx) {
    int O = m->nngc, K = m->K, Hc = m->Hc, d = m->d;
    const float *hn = s->xn + (size_t)b * d;
    float gate[8];
    for (int o = 0; o < O; o++) {
        __m256 a = _mm256_setzero_ps();
        for (int i = 0; i < d; i += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(m->cgw + (size_t)o * d + i), _mm256_loadu_ps(hn + i), a);
        gate[o] = hsum(a) + m->cgb[o];
    }
    /* only entries with cnt > 0 are ever used (masked in both modes) */
    for (int o = 0; o < O; o++) {
        float tot = s->ftot[b][o], lt = logf(tot + 1), f1 = log1pf(tot);
        const float *w0 = m->cw1 + (o * 3 + 0) * Hc, *w1 = m->cw1 + (o * 3 + 1) * Hc, *w2 = m->cw1 + (o * 3 + 2) * Hc;
        const float *b1 = m->cb1 + o * Hc, *v2 = m->cw2 + o * Hc;
        for (int k = 0; k < K; k++) {
            float c = s->fcnt[b][o * K + k];
            if (!(c > 0)) { bias[o * K + k] = 0; continue; }
            float f0 = logf(c + 0.5f) - lt, f2 = log1pf(c), acc = m->cb2[o];
            int j = 0;
            if (Hc % 8 == 0) {
                __m256 F0 = _mm256_set1_ps(f0), F1 = _mm256_set1_ps(f1), F2 = _mm256_set1_ps(f2), a = _mm256_setzero_ps(), z = _mm256_setzero_ps();
                for (; j < Hc; j += 8) {
                    __m256 h = _mm256_fmadd_ps(F0, _mm256_loadu_ps(w0 + j), _mm256_loadu_ps(b1 + j));
                    h = _mm256_fmadd_ps(F1, _mm256_loadu_ps(w1 + j), h);
                    h = _mm256_fmadd_ps(F2, _mm256_loadu_ps(w2 + j), h);
                    a = _mm256_fmadd_ps(_mm256_max_ps(h, z), _mm256_loadu_ps(v2 + j), a);
                }
                acc += hsum(a);
            }
            for (; j < Hc; j++) {
                float hj = f0 * w0[j] + f1 * w1[j] + f2 * w2[j] + b1[j];
                if (hj > 0) acc += hj * v2[j];
            }
            bias[o * K + k] = m->mix ? acc + gate[o] : acc / (1 + expf(-gate[o]));
        }
    }
    if (!m->mix) return;
    float mxv = -1e30f; int any = 0;
    for (int i = 0; i < O * K; i++) if (s->fcnt[b][i] > 0) { any = 1; if (bias[i] > mxv) mxv = bias[i]; }
    mx->nc = 0;
    if (any) {
        double z = 0;
        for (int i = 0; i < O * K; i++) if (s->fcnt[b][i] > 0) { mx->ctok[mx->nc] = s->ftok[b][i]; z += mx->cp[mx->nc++] = exp((double)bias[i] - mxv); }
        for (int i = 0; i < mx->nc; i++) mx->cp[i] /= z;
    }
    __m256 a = _mm256_setzero_ps();
    for (int i = 0; i < d; i += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(m->mgw + i), _mm256_loadu_ps(hn + i), a);
    double g = (double)m->mgb[0] + hsum(a);
    for (int o = 0; o < O; o++) g += m->mgw[d + o] * (s->ftot[b][o] > 0 ? 1.0 : 0.0) + m->mgw[d + O + o] * log1p((double)s->ftot[b][o]);
    mx->lam = any ? 1.0 / (1.0 + exp(-g)) : 0.0;
}

/* exact NLL (nats) of target y for stream b after step(want_head) */
static double nll(const Model *m, State *s, int b, int y) {
    float bias[128]; Mix mx; mx.lam = 0; mx.nc = 0;
    double lp;
    if (m->nngc) { pstart(); count_feats(m, s, b, bias, &mx); ptick(P_FEAT); }
    pstart();
    const float *hn = s->xn + (size_t)b * m->d;
    if (m->hierC) {
        float *lc = s->logits + (size_t)b * 0;
        linear(&m->headc, hn, lc, 1);
        ptick(P_HEADC);
        int c = m->cls_of[y];
        double lpc = lc[c] - logsumexp(lc, m->hierC);
        Lin blk = lin_rows(&m->head, m->cls_off[c], m->cls_off[c + 1] - m->cls_off[c]);
        pstart();
        linear(&blk, hn, lc, 1);
        ptick(P_HEAD);
        lp = lpc + lc[m->cls_pos[y]] - logsumexp(lc, m->cls_n[c]);
    } else {
        float *lg = s->logits + (size_t)b * m->V;
        if (m->nngc && !m->mix)
            for (int i = 0; i < m->nngc * m->K; i++) if (s->fcnt[b][i] > 0) lg[s->ftok[b][i]] += bias[i];
        lp = lg[y] - logsumexp(lg, m->V);
    }
    if (m->mix) {
        double pc = 0;
        for (int i = 0; i < mx.nc; i++) if (mx.ctok[i] == y) pc += mx.cp[i];
        double lam = mx.lam, a = log1p(-fmin(lam, 1 - 1e-6)) + lp, bb = log((double)(float)(lam * pc) + (double)1e-30f);
        double hi = fmax(a, bb);
        lp = hi + log(exp(a - hi) + exp(bb - hi));
    }
    ptick(P_SMAX);
    return -lp;
}

static inline double urand(uint64_t *r) { uint64_t x = *r; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *r = x; return (x >> 11) * (1.0 / 9007199254740992.0); }
static int sample_from(float *p, int n, uint64_t *rng, double *lp) {
    float mx = vmax(p, n); double se = expsum(p, n, mx, 1), u = urand(rng) * se, c = 0;
    int t = n - 1;
    for (int v = 0; v < n; v++) { c += p[v]; if (c > u) { t = v; break; } }
    *lp += log(p[t] / se);
    return t;
}
/* sample from the model distribution for stream b */
static int sample(const Model *m, State *s, int b, uint64_t *rng, double *lp) {
    float bias[128]; Mix mx; mx.lam = 0; mx.nc = 0;
    if (m->nngc) { pstart(); count_feats(m, s, b, bias, &mx); ptick(P_FEAT); }
    pstart();
    if (m->mix && mx.nc && urand(rng) < mx.lam) {
        double u = urand(rng), c = 0; int t = mx.ctok[mx.nc - 1];
        for (int i = 0; i < mx.nc; i++) { c += mx.cp[i]; if (c > u) { t = mx.ctok[i]; break; } }
        ptick(P_SMAX);
        return t;
    }
    const float *hn = s->xn + (size_t)b * m->d;
    if (m->hierC) {
        float *lc = s->logits + (size_t)b * 0;
        linear(&m->headc, hn, lc, 1);
        ptick(P_HEADC);
        int c = sample_from(lc, m->hierC, rng, lp);
        Lin blk = lin_rows(&m->head, m->cls_off[c], m->cls_off[c + 1] - m->cls_off[c]);
        pstart();
        linear(&blk, hn, lc, 1);
        ptick(P_HEAD);
        int j = sample_from(lc, m->cls_n[c], rng, lp);
        ptick(P_SMAX);
        return m->cls_tok[m->cls_off[c] + j];
    }
    float *lg = s->logits + (size_t)b * m->V;
    if (m->nngc && !m->mix)
        for (int i = 0; i < m->nngc * m->K; i++) if (s->fcnt[b][i] > 0) lg[s->ftok[b][i]] += bias[i];
    int t = sample_from(lg, m->V, rng, lp);
    ptick(P_SMAX);
    return t;
}

static void print_prof(double toks, double secs) {
    if (!prof) return;
    uint64_t tot = 0; for (int k = 0; k < P_N; k++) tot += pcyc[k];
    double t0 = now(); uint64_t c0 = __rdtsc(); while (now() - t0 < 0.05) ; double ghz = (__rdtsc() - c0) / ((now() - t0) * 1e9);
    fprintf(stderr, "breakdown (us/token over %.0f tokens):\n", toks);
    for (int k = 0; k < P_N; k++) if (pcyc[k]) fprintf(stderr, "  %-16s %8.2f  (%4.1f%%)\n", pname[k], pcyc[k] / ghz / 1e3 / toks, 100.0 * pcyc[k] / tot);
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
    int a = 1, kvt = 0, B = 1, cap = 0;
    const char *ngdir = 0, *ngidx = "tmp/ngidx", *orders_override = 0;
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "-p")) prof = 1;
        else if (!strcmp(argv[a], "-nopf")) nopf = 1;
        else if (!strcmp(argv[a], "-populate")) populate = 1;
        else if (!strcmp(argv[a], "-ring")) ring = 1;
        else if (!strcmp(argv[a], "-hugekeys")) hugecopy = 1;
        else if (!strcmp(argv[a], "-huge")) hugecopy = 2;
        else if (!strcmp(argv[a], "-orders") && a + 1 < argc) orders_override = argv[++a];
        else if (!strcmp(argv[a], "-k16")) kvt = 1;
        else if (!strcmp(argv[a], "-kv") && a + 1 < argc) { a++; kvt = !strcmp(argv[a], "f16") ? 1 : !strcmp(argv[a], "i8") ? 2 : 0; }
        else if (!strcmp(argv[a], "-b") && a + 1 < argc) B = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-c") && a + 1 < argc) cap = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-ngdir") && a + 1 < argc) ngdir = argv[++a];
        else if (!strcmp(argv[a], "-ngidx") && a + 1 < argc) ngidx = argv[++a];
        else die("unknown option");
    }
    if (argc - a < 3 || B < 1 || B > 1024) {
        fprintf(stderr, "usage: %s [-p] [-kv f32|f16|i8] [-c ctx] [-nopf] MODEL.bin score FILE.u16 [maxdocs] [skipdocs]\n"
                        "       %s [opts] [-b B] MODEL.bin gen PROMPT_TOKENS N [prompt.u16] [seed]\n"
                        "       %s [opts] MODEL.bin mm B [reps]\n", argv[0], argv[0], argv[0]);
        return 2;
    }
    Model m; memset(&m, 0, sizeof m); load(&m, argv[a]);
    if (!cap || cap > m.ctx) cap = m.ctx;
    static const char *kvn[3] = {"f32", "f16", "i8"}, *ltn[3] = {"f32", "int8", "int4"};
    fprintf(stderr, "model V=%d d=%d L=%d H=%d ctx=%d ng=%d ngc=%d(%s,K=%d) hier=%d pkm=%d lin=%s/g%d head=%s emb=%s kv=%s\n",
            m.V, m.d, m.L, m.H, cap, m.nng, m.nngc, m.mix ? "mix" : "loglin", m.K, m.hierC, m.pkm_n,
            ltn[m.ly[0].qkv.type], m.ly[0].qkv.G, ltn[m.head.type], m.emb.type ? "int8" : "f32", kvn[kvt]);
    if (orders_override) { /* lookbench only: restrict the count tables */
        m.nngc = 0; for (char *q = (char *)orders_override; *q;) { m.ngc[m.nngc++] = (int)strtol(q, &q, 10); if (*q == ',') q++; }
    }
    if (m.nngc) { double t0 = now(); ngt_open(&m, ngdir ? ngdir : m.ngc_dir, ngidx); fprintf(stderr, "count tables ready in %.2fs\n", now() - t0); }
    if (!strcmp(argv[a + 1], "score")) {
        State s; state_init(&s, &m, 1, kvt, cap);
        long nt; uint16_t *toks = read_u16(argv[a + 2], &nt);
        long maxdocs = argc > a + 3 ? atol(argv[a + 3]) : -1, skip = argc > a + 4 ? atol(argv[a + 4]) : 0;
        long *starts = malloc((nt + 2) * sizeof(long)); long ns = 0;
        for (long i = 0; i < nt; i++) if (toks[i] == 0) starts[ns++] = i;
        long ndoc = ns; starts[ns] = nt;
        if (skip > ndoc) skip = ndoc;
        long hi = maxdocs >= 0 && skip + maxdocs < ndoc ? skip + maxdocs : ndoc;
        double bits = 0; long scoredtok = 0, fwd = 0; int ctx = cap;
        double t0 = now();
        for (long di = skip; di < hi; di++) {
            const uint16_t *doc = toks + starts[di]; long n = starts[di + 1] - starts[di];
            long scored = 1, st = 0;
            if (ring) { /* codec mode: one forward per token, KV ring of ctx entries */
                s.n[0] = 0; s.pos[0] = 0;
                for (long p = 0; p + 1 < n; p++) {
                    int tk = doc[p];
                    step(&m, &s, &tk, &doc, &p, 1); fwd++;
                    bits += nll(&m, &s, 0, doc[p + 1]) / M_LN2; scoredtok++;
                }
                continue;
            }
            while (scored < n) {
                long en = st + ctx < n ? st + ctx : n;
                s.n[0] = 0; s.pos[0] = 0;
                for (long p = st; p < en; p++) {
                    int head = p >= scored - 1 && p <= en - 2, tk = doc[p];
                    step(&m, &s, &tk, &doc, &p, head); fwd++;
                    if (head) { bits += nll(&m, &s, 0, doc[p + 1]) / M_LN2; scoredtok++; }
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
        State s; state_init(&s, &m, B, kvt, cap);
        int P = atoi(argv[a + 2]); long N = atol(argv[a + 3]);
        const char *pf = argc > a + 4 ? argv[a + 4] : "data/tok8k/dev.u16";
        uint64_t seed = argc > a + 5 ? strtoull(argv[a + 5], 0, 10) : 12345;
        long nt; uint16_t *toks = read_u16(pf, &nt);
        if (P < 1) P = 1;
        if ((long)P * B > nt) die("prompt file too short");
        long tot = P + N;
        uint16_t *seq = malloc((size_t)B * tot * 2 + 2);
        uint64_t *rng = malloc(B * sizeof(uint64_t));
        int *tk = malloc(B * sizeof(int));
        const uint16_t **hist = malloc(B * sizeof *hist); long *hp = malloc(B * sizeof(long));
        for (int b = 0; b < B; b++) { memcpy(seq + (size_t)b * tot, toks + (size_t)b * P, P * 2); rng[b] = seed + b; hist[b] = seq + (size_t)b * tot; }
        double t0 = now();
        for (long p = 0; p < P; p++) {
            for (int b = 0; b < B; b++) { tk[b] = seq[(size_t)b * tot + p]; hp[b] = p; }
            step(&m, &s, tk, hist, hp, p == P - 1);
        }
        double t1 = now();
        memset(pcyc, 0, sizeof pcyc);
        double lp = 0;
        for (long i = 0; i < N; i++) {
            long p = P + i;
            for (int b = 0; b < B; b++) {
                int t = sample(&m, &s, b, &rng[b], &lp);
                seq[(size_t)b * tot + p] = t; tk[b] = t; hp[b] = p;
            }
            step(&m, &s, tk, hist, hp, 1);
        }
        double t2 = now(), us = (t2 - t1) * 1e6 / ((double)N * B);
        printf("prompt %d tokens x %d streams: %.2f us/token (no head except last)\n", P, B, (t1 - t0) * 1e6 / ((double)P * B));
        printf("gen %ld tokens x %d streams (context %d..%ld, cache cap %d): %.2f us/token = %.3f us/byte @3.848 B/tok\n",
               N, B, P, P + N, cap, us, us / 3.848);
        printf("stream0 first tokens:");
        for (long i = 0; i < N && i < 16; i++) printf(" %d", seq[P + i]);
        printf("\n");
        print_prof((double)N * B, t2 - t1);
    } else if (!strcmp(argv[a + 1], "lookbench")) {
        /* count-table lookup latency alone: all orders for each position of FILE */
        if (!m.nngc) die("model has no count tables");
        long nt; uint16_t *toks = read_u16(argv[a + 2], &nt);
        long N = argc > a + 3 ? atol(argv[a + 3]) : 100000; if (N > nt) N = nt;
        State s; state_init(&s, &m, 1, kvt, cap);
        for (int pass = 0; pass < 2; pass++) {
            double t0 = now(); long found = 0;
            for (long p = 0; p < N; p++) {
                for (int st = 0; st < 4; st++) ngc_stage(&m, &s, 0, st, toks, p);
                for (int o = 0; o < m.nngc; o++) found += s.ftot[0][o] > 0;
            }
            double el = now() - t0;
            printf("lookbench pass %d: %ld positions x %d orders: %.3f us/token (%.0f ns/order), hit rate %.3f\n", pass, N, m.nngc,
                   el * 1e6 / N, el * 1e9 / N / m.nngc, (double)found / N / m.nngc);
        }
        /* software-pipelined: stage k for position p+3-k (4 positions in flight, streams = positions) */
        State s4; state_init(&s4, &m, 4, kvt, cap);
        double t0 = now(); long found = 0;
        for (long p = 0; p < N + 3; p++) {
            for (int st = 3; st >= 0; st--) {
                long q = p - 3 + st;   /* stage 0 handles q = p - 3 + 0? -> run stage st on position p - st */
                (void)q;
                long pp = p - st;
                if (pp >= 0 && pp < N) ngc_stage(&m, &s4, pp & 3, st, toks, pp);
            }
            if (p >= 3) for (int o = 0; o < m.nngc; o++) found += s4.ftot[(p - 3) & 3][o] > 0;
        }
        double el = now() - t0;
        printf("lookbench pipelined: %.3f us/token (%.0f ns/order), hit rate %.3f\n", el * 1e6 / N, el * 1e9 / N / m.nngc, (double)found / N / m.nngc);
    } else if (!strcmp(argv[a + 1], "mm")) {
        int Bm = atoi(argv[a + 2]), reps = argc > a + 3 ? atoi(argv[a + 3]) : 200;
        State s; state_init(&s, &m, Bm, kvt, cap);
        for (int i = 0; i < Bm * m.d; i++) s.xn[i] = s.att[i] = 0.01f * ((i * 7919) % 201 - 100);
        for (int i = 0; i < Bm * m.F; i++) s.h[i] = 0.01f * ((i * 7919) % 201);
        double tl = 0, macs_l = 0;
        for (int l = 0; l < m.L; l++) macs_l += 4.0 * m.d * m.d + 2.0 * m.d * m.F;
        for (int r = 0; r < reps + 5; r++) {
            double t0 = now();
            for (int l = 0; l < m.L; l++) {
                const Layer *y = &m.ly[l];
                linear(&y->qkv, s.xn, s.qkv, Bm); linear(&y->o, s.att, s.x, Bm);
                linear(&y->fc, s.xn, s.h, Bm); linear(&y->pr, s.h, s.x, Bm);
            }
            if (r >= 5) tl += now() - t0;
        }
        double n = (double)reps * Bm;
        printf("mm B=%d: layers %.2f us/token (%.1f GMAC/s)\n", Bm, tl * 1e6 / n, macs_l * n / tl / 1e9);
    } else die("unknown mode");
    return 0;
}
