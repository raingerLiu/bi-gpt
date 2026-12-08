// Q3: 等内存预算下，上下文族数量 K 的边际收益
// 每字节 8 次二分类；K 张表（每张 2^B 桶，基线存两个 8 bit 计数）；整数 logistic mixing。
// 关键设计：固定"总表项数"= 2^TB，K 越大每张表越小 —— 比的是"上下文的多样性"，不是"内存大小"。
//
// 用法: ./q3 -f data/tinyshakespeare.txt -n 1000000 -k 32 -t 22
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <limits.h>
#include "range_coder.h"
#include "codec_frame.h"
#include "q3_tables.h"
#include "group_mixer.h"
#include "credit.h"
#include "long_match.h"

#define MAXK 1024
#define MAXOFF 16

typedef struct { int n; int off[MAXOFF]; int type; } Fam;   // type 0=ngram 1=word 2=match
static Fam fam[MAXK];
static int NF = 0;

static uint16_t *tab[MAXK];
static int use_word = 0, use_match = 0, use_ind = 0;
static int flat_gate = 0, no_apm = 0;   // 消融：压平门控 / 关掉 APM
static uint32_t wcur = 0, wprev = 0;      // 词模型状态
static uint32_t *mtab;                    // 4 字节上下文 -> 位置
static int mactive = 0, mrun = 0; static uint8_t mpred = 0;
static int32_t mloc = -1;                 // 匹配来源位置（仅 dump 用，追provenance）
static char wctx[64]; static int wctxlen = 0;  // 当前词（仅 dump 用）
static uint32_t hist1[256], hist2[65536];   // 间接模型：某上下文之后出现过什么
static int use_groups;
static GroupMixer gm;
static unsigned char group_slot[MAXK];
static int B;
static int KG;
static int32_t *w;             // 2048 组（bit×c0低8位）× K
static uint16_t p_tab[65536];  // (n0,n1) -> p(12bit)，Laplace 计数估计
static uint16_t *apm;          // SSE/APM 1: 65536 上下文 × 33 插值点
static uint16_t *apm2;         // SSE/APM 2: 1024 上下文（按匹配状态分裂）× 33

#include "state_map.h"

static int use_sm = SM_OFF;
static uint8_t *sm_tab[MAXK];
static uint16_t *sm_prob;

static inline uint16_t *sm_map(int i, int bit) {
    return sm_prob + ((size_t)i * 8 + bit) * 256;
}

static inline unsigned bucket_read(int i, uint32_t h, int bit, int *p, int *gate) {
    unsigned e;
    if (use_sm) {
        e = sm_tab[i][h];
        *p = sm_predict(sm_map(i, bit), e);
        *gate = flat_gate ? 0 : sm_gate[e];
    } else {
        e = tab[i][h];
        *p = p_tab[e];
        unsigned cnt = (e & 255) + (e >> 8);
        *gate = flat_gate ? 0 : (!cnt ? 0 : cnt <= 2 ? 1 : cnt <= 8 ? 2 : 3);
    }
    return e;
}

/* 文档级回滚：评分时可在文档内在线学习，文档结束后撤销全部写入（类比 GPT-2 的上下文窗口） */
typedef struct { void *p; uint32_t v; uint32_t sz; } UndoRec;
static int undo_on; static UndoRec *ulog; static size_t ulen, ucap;
static inline void undo_push(void *p, uint32_t sz) {
    if (!undo_on) return;
    if (ulen == ucap) {
        ucap = ucap ? ucap * 2 : (1u << 20);
        ulog = realloc(ulog, ucap * sizeof *ulog);
        if (!ulog) { fprintf(stderr, "oom undo log\n"); exit(1); }
    }
    uint32_t v = sz == 1 ? *(uint8_t *)p : sz == 2 ? *(uint16_t *)p : *(uint32_t *)p;
    ulog[ulen++] = (UndoRec){ p, v, sz };
}
static inline void undo_rollback(void) {
    while (ulen) {
        UndoRec r = ulog[--ulen];
        if (r.sz == 1) *(uint8_t *)r.p = (uint8_t)r.v;
        else if (r.sz == 2) *(uint16_t *)r.p = (uint16_t)r.v;
        else *(uint32_t *)r.p = r.v;
    }
}

static inline void bucket_learn(int i, uint32_t h, int bit, unsigned e, unsigned target) {
    if (use_sm) undo_push(&sm_tab[i][h], 1); else undo_push(&tab[i][h], 2);
    if (use_sm) {
        sm_learn(sm_map(i, bit), e, target);
        sm_tab[i][h] = sm_next[e][target];
    } else {
        unsigned n0 = e & 255, n1 = e >> 8;
        if (n0 == 255 || n1 == 255) { n0 >>= 1; n1 >>= 1; }
        tab[i][h] = (uint16_t)((n0 + (1 - target)) | ((n1 + target) << 8));
    }
}

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

static int same_offsets(const Fam *a, const Fam *b){
    if (a->n != b->n) return 0;
    for (int i = 0; i < a->n; i++) if (a->off[i] != b->off[i]) return 0;
    return 1;
}
static void add_fam_t(int n, const int *off, int K, int type){
    if (NF >= K) return;
    Fam f; f.n = n; f.type = type;
    for (int i = 0; i < n; i++) f.off[i] = off[i];
    if (type == 0) for (int j = 0; j < NF; j++) if (fam[j].type == 0 && same_offsets(&fam[j], &f)) return;
    fam[NF++] = f;
}
static void add_fam(int n, const int *off, int K){ add_fam_t(n, off, K, 0); }
static void build_families(int K){
    NF = 0;
    int nord = K - (use_word ? 1 : 0) - (use_match ? 1 : 0) - (use_ind ? 1 : 0);
    if (nord < 1) nord = 1;
    int off[MAXOFF];
    for (int o = 1; o <= 16 && NF < nord; o++) {          // 1..16 阶
        for (int j = 0; j < o; j++) off[j] = j + 1;
        add_fam(o, off, K);
    }
    for (int a = 1; a <= 16 && NF < nord; a++)            // 稀疏二元
        for (int b = a + 2; b <= 20 && NF < nord; b++) {
            off[0] = a; off[1] = b; add_fam(2, off, K);
        }
    uint64_t s = 12345;                                 // 稀疏三元
    while (NF < nord) {
        s = s*6364136223846793005ULL + 1; int a = 1 + (int)((s >> 33) % 20);
        s = s*6364136223846793005ULL + 1; int b = 1 + (int)((s >> 33) % 20);
        s = s*6364136223846793005ULL + 1; int c = 1 + (int)((s >> 33) % 20);
        if (a == b || b == c || a == c) continue;
        if (a > b) { int t = a; a = b; b = t; }
        if (b > c) { int t = b; b = c; c = t; }
        if (a > b) { int t = a; a = b; b = t; }
        off[0] = a; off[1] = b; off[2] = c; add_fam(3, off, K);
        if (NF > 4000) break;
    }
    if (use_word)  { int o[2] = {0,0}; add_fam_t(2, o, K, 1); }
    if (use_match) { int o[2] = {0,0}; add_fam_t(2, o, K, 2); }
    if (use_ind)   { int o[2] = {0,0}; add_fam_t(2, o, K, 3); }
}


/* build_families puts all consecutive orders first. Their salted FNV
 * hashes are exact prefixes of one another. The remaining sparse contexts
 * keep their original order and hash. */
static inline void context_bases(const unsigned char *buf, long pos, uint32_t *base) {
    unsigned prev = pos ? buf[pos - 1] : 0;
    uint32_t prefix = 0x811c9dc5u;
    int dense = KG - use_word - use_match - use_ind;
    if (dense > MAXOFF) dense = MAXOFF;
    int i = 0;
    for (; i < dense; ++i) {
        unsigned c = pos > i ? buf[pos - i - 1] : 0;
        prefix = (prefix ^ (c + 0x9e37u * (unsigned)(i + 1))) * 16777619u;
        base[i] = prefix;
    }
    for (; i < KG; ++i) {
        const Fam *f = &fam[i];
        if (f->type == 0) {
            uint32_t h = 0x811c9dc5u;
            for (int j = 0; j < f->n; ++j) {
                int d = f->off[j];
                unsigned c = pos >= d ? buf[pos - d] : 0;
                h = (h ^ (c + 0x9e37u * (unsigned)(j + 1))) * 16777619u;
            }
            base[i] = h;
        } else if (f->type == 1) {
            base[i] = (wcur * 2654435761u) ^ (wprev ? 0x5A5Au : 0u);
        } else if (f->type == 2) {
            base[i] = mactive ? ((mpred * 2654435761u) ^ (unsigned)(mrun < 15 ? mrun : 15) ^ 0x5EEDu) : 0x5EEDu;
        } else {
            base[i] = (hist1[prev] * 2654435761u) ^ (prev << 8) ^ 0x1DE1u;
        }
    }
}

typedef struct { int64_t dot[3], weight[3]; } GroupSums;

static inline void group_add(GroupSums *g, int i, int64_t dot, int64_t weight) {
    unsigned j = group_slot[i];
    g->dot[j] += dot;
    g->weight[j] += weight;
}

static inline int group_predict(const GroupSums *g, int c0, int d, GroupMixerPrediction *state) {
    int logits[GM_INPUTS] = {d, 0, 0, 0};
    for (int j = 0; j < 3; j++)
        if (g->weight[j]) logits[j + 1] = (int)(g->dot[j] / g->weight[j]);
    return gm_predict(&gm, (unsigned)c0, mactive, logits, state);
}

/* ---------- 只读预测（供 dump 用，与主循环同构） ---------- */
static int rd_pmix(unsigned char *buf, long pos, int bit, int c0, uint32_t *b,
                   int *o_pmix, int *o_r1, int *o_r2, int *o_idx, int *o_n0, int *o_n1,
                   int *o_p, int *o_wt, int *o_st, int64_t *o_dot, int64_t *o_wabs)
{
    int stv[MAXK], bkt[MAXK];
    int64_t dot = 0, wabs = 0;
    GroupSums groups = {0};
    for (int i = 0; i < KG; i++) {
        uint32_t h = ((b[i] ^ (uint32_t)c0) * 16777619u) >> (32 - B);
        int p;
        unsigned e = bucket_read(i, h, bit, &p, &bkt[i]);
        stv[i] = st_tab[p];
        int n0 = use_sm ? sm_n0[e] : (int)(e & 255);
        int n1 = use_sm ? sm_n1[e] : (int)(e >> 8);
        int wi = (((bit << 8) | (c0 & 0xFF)) * 4 * KG) + bkt[i] * KG + i;
        int64_t term = (int64_t)w[wi] * stv[i];
        int64_t weight = w[wi] >= 0 ? w[wi] : -(int64_t)w[wi];
        dot += term;
        wabs += weight;
        if (use_groups) group_add(&groups, i, term, weight);
        if (o_idx) { o_idx[i] = (int)h; o_n0[i] = n0; o_n1[i] = n1; o_p[i] = p; o_wt[i] = w[wi]; }
        if (o_st) o_st[i] = stv[i];
    }
    if (o_dot) *o_dot = dot;
    if (o_wabs) *o_wabs = wabs;
    int d = (int)(dot / (wabs > 0 ? wabs : 1));
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    if (use_groups) d = group_predict(&groups, c0, d, NULL);
    int pm = sq_tab[d + 2048];
    unsigned prevb = (pos > 0) ? buf[pos - 1] : 0;
    unsigned a1 = ((unsigned)(c0 & 0xFF) << 8) | prevb;
    int idx1 = pm >> 7, fr1 = pm & 127; if (idx1 > 31) { idx1 = 31; fr1 = 127; }
    int rf = (apm[a1*33+idx1]*(128-fr1) + apm[a1*33+idx1+1]*fr1) >> 7;
    int pf = no_apm ? pm : ((pm + 3*rf) >> 2); if (pf < 1) pf = 1; if (pf > 4095) pf = 4095;
    unsigned mst = (use_match ? (unsigned)((mactive ? 2 : 0) | (mrun >= 4 ? 1 : 0)) : 0u);
    unsigned a2 = ((unsigned)(c0 & 0xFF) << 2) | mst;
    int idx2 = pf >> 7, fr2 = pf & 127; if (idx2 > 31) { idx2 = 31; fr2 = 127; }
    int r2v = (apm2[a2*33+idx2]*(128-fr2) + apm2[a2*33+idx2+1]*fr2) >> 7;
    int pf2 = no_apm ? pf : ((pf + r2v) >> 1); if (pf2 < 1) pf2 = 1; if (pf2 > 4095) pf2 = 4095;
    *o_pmix = pm; *o_r1 = pf; *o_r2 = pf2;
    return pf2;
}

static void walk_dist(unsigned char *buf, long pos, int c0, int bit, int lo, int hi,
                      double prob, int *out, uint32_t *b) {
    if (bit == 8) { out[lo] = (int)(prob * 1048576.0 + 0.5); return; }
    int pm, r1, r2;
    int pf = rd_pmix(buf, pos, bit, c0, b, &pm, &r1, &r2, NULL, NULL, NULL, NULL, NULL,
                     NULL, NULL, NULL);
    double p = pf / 4096.0;
    int mid = (lo + hi) >> 1;
    walk_dist(buf, pos, c0 << 1, bit + 1, lo, mid, prob * (1 - p), out, b);
    walk_dist(buf, pos, (c0 << 1) | 1, bit + 1, mid, hi, prob * p, out, b);
}

static void jstr(FILE *out, const unsigned char *s, int n){
    fputc('"', out);
    for (int i = 0; i < n; i++) {
        unsigned c = s[i];
        if (c == '"' || c == '\\') { fputc('\\', out); fputc((int)c, out); }
        else if (c >= 32 && c < 127) fputc((int)c, out);
        else if (c == '\n') fputs("\\n", out);
        else fprintf(out, "\\x%02x", c);
    }
    fputc('"', out);
}

static void dump_at(unsigned char *buf, long pos, FILE *out) {
    uint32_t b[MAXK];
    int o_idx[MAXK], o_n0[MAXK], o_n1[MAXK], o_p[MAXK], o_wt[MAXK];
    context_bases(buf, pos, b);
    fprintf(out, "{\"pos\":%ld,\"byte\":%d,\"bits\":[", pos, buf[pos]);
    int c0 = 1;
    for (int bit = 0; bit < 8; bit++) {
        int target = (buf[pos] >> (7 - bit)) & 1;
        int pm, r1, r2, o_st[MAXK]; int64_t o_dot = 0, o_wabs = 0;
        rd_pmix(buf, pos, bit, c0, b, &pm, &r1, &r2, o_idx, o_n0, o_n1, o_p, o_wt,
                o_st, &o_dot, &o_wabs);
        fprintf(out, "%s{\"bit\":%d,\"target\":%d,\"c0\":%d,\"pmix\":%d,\"r1\":%d,\"r2\":%d,\"rows\":[",
                bit ? "," : "", bit, target, c0, pm, r1, r2);
        for (int i = 0; i < KG; i++)
        {
            unsigned char cb[64]; int cn = 0;
            if (fam[i].type == 0) {
                int n = fam[i].n > 20 ? 20 : fam[i].n;
                for (int j = n - 1; j >= 0; j--) {            // 远 -> 近
                    int d = fam[i].off[j];
                    cb[cn++] = (pos - d >= 0) ? buf[pos - d] : 0;
                }
            } else if (fam[i].type == 1) {
                if (wctxlen == 0) cn = snprintf((char*)cb, sizeof cb, "(no word: prev byte not a letter)");
                for (int j = 0; j < wctxlen && cn < 60; j++) cb[cn++] = (unsigned char)wctx[j];
            } else if (fam[i].type == 2) {
                if (mactive) cn = snprintf((char*)cb, sizeof cb, "4B@pos-%ld -> 0x%02x", pos - (long)mloc, mpred);
                else cn = snprintf((char*)cb, sizeof cb, "(no match)");
            } else {
                unsigned pb = (pos > 0) ? buf[pos - 1] : 0;
                cn = snprintf((char*)cb, sizeof cb, "prev 0x%02x", pb);
            }
            fprintf(out, "%s{\"i\":%d,\"idx\":%d,\"n0\":%d,\"n1\":%d,\"p\":%d,\"wt\":%d,\"ctx\":",
                    i ? "," : "", i, o_idx[i], o_n0[i], o_n1[i], o_p[i], o_wt[i]);
            jstr(out, cb, cn);
            fputc('}', out);
        }
        unsigned prevb2 = (pos > 0) ? buf[pos - 1] : 0;
        unsigned a1x = ((unsigned)(c0 & 0xFF) << 8) | prevb2;
        unsigned mstx = (use_match ? (unsigned)((mactive ? 2 : 0) | (mrun >= 4 ? 1 : 0)) : 0u);
        unsigned a2x = ((unsigned)(c0 & 0xFF) << 2) | mstx;
        fprintf(out, "],\"wg\":[");
        for (int i = 0; i < KG; i++) {
            fprintf(out, "%s[", i ? "," : "");
            for (int bb = 0; bb < 4; bb++) {
                int wi = (((bit << 8) | (c0 & 0xFF)) * 4 * KG) + bb * KG + i;
                fprintf(out, "%s%d", bb ? "," : "", w[wi]);
            }
            fprintf(out, "]");
        }
        fprintf(out, "],\"st\":[");
        for (int i = 0; i < KG; i++) fprintf(out, "%s%d", i ? "," : "", o_st[i]);
        fprintf(out, "],\"dot\":%lld,\"wabs\":%lld,\"d\":%d,\"apm1\":[",
                (long long)o_dot, (long long)o_wabs,
                (int)(o_dot / (o_wabs > 0 ? o_wabs : 1)));

        for (int q = 0; q < 33; q++) fprintf(out, "%s%d", q ? "," : "", apm[a1x*33+q]);
        fprintf(out, "],\"apm2\":[");
        for (int q = 0; q < 33; q++) fprintf(out, "%s%d", q ? "," : "", apm2[a2x*33+q]);
        fprintf(out, "]}");
        c0 = (c0 << 1) | target;
    }
    int dist[256] = {0};
    walk_dist(buf, pos, 1, 0, 0, 256, 1.0, dist, b);
    fprintf(out, "],\"dist\":[");
    for (int i = 0; i < 256; i++) fprintf(out, "%s%d", i ? "," : "", dist[i]);
    fprintf(out, "]}");
}

static int decimal(const char *s, long lo, long hi, long *out) {
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || end == s || *end || n < lo || n > hi) return -1;
    *out = n;
    return 0;
}

int main(int argc, char **argv){
    _Static_assert((-3 >> 1) == -2, "BGQ1 requires arithmetic signed right shift");
    const double started = now();
    enum { MEASURE, ENCODE, DECODE } mode = MEASURE;
    const char *destination = NULL;
    FILE *coded = NULL;
    rc_encoder enc = {0};
    rc_decoder dec = {0};
    uint32_t crc = UINT32_MAX;
    biq_header frame = {0};
    enum { CREDIT_LEGACY, CREDIT_L1, CREDIT_APM } credit = CREDIT_LEGACY;
    int configured = 0, standalone = 0, use_long_match = 0;
    LongMatch lm = {0};
    const char *fn = "data/tinyshakespeare.txt";
    long N = -1; int K = 32, TB = 22; int lr_shift = -1;
    long dump_pos = -1; const char *dump_file = NULL; FILE *dump_out = NULL;
    long gen_len = 0; double gen_temp = 1.0; /* -g <bytes> [-T <temp>] 生成模式 */
    const char *eval_fn = NULL; int frozen = 0, doc_reset = 0;   /* --eval FILE：训练后在留出文本上评分；--frozen 评分时不学习 */
    for (int i = 1; i < argc; i++) {
        const char *opt = argv[i];
        if (!strcmp(opt, "--help")) {
            puts("q3 -f INPUT [-n BYTES] [-k FAMILIES] [-t TOTAL_BITS] [-w -m -i] [-M | --state-counts] [--two-level | --credit-l1 | --credit-apm] [--long-match]\n"
                 "q3 -f INPUT [model options] --encode NEW_FILE\n"
                 "q3 -f ARCHIVE --decode NEW_FILE (model options come from archive)");
            return 0;
        }
        if (!strcmp(opt, "-w")) use_word = 1, configured = 1;
        else if (!strcmp(opt, "-m")) use_match = 1, configured = 1;
        else if (!strcmp(opt, "-i")) use_ind = 1, configured = 1;
        else if (!strcmp(opt, "-G")) flat_gate = 1, configured = 1;
        else if (!strcmp(opt, "-A")) no_apm = 1, configured = 1;
        else if (!strcmp(opt, "-M")) use_sm = SM_SUFFIX, configured = 1;
        else if (!strcmp(opt, "--state-counts")) use_sm = SM_COUNTS, configured = 1;
        else if (!strcmp(opt, "--two-level")) use_groups = 1, configured = 1;
        else if (!strcmp(opt, "--credit-l1")) credit = CREDIT_L1;
        else if (!strcmp(opt, "--credit-apm")) credit = CREDIT_APM, configured = 1;
        else if (!strcmp(opt, "--long-match")) use_long_match = 1, configured = 1;
        else if (!strcmp(opt, "-s")) standalone = 1;
        else if (!strcmp(opt, "--frozen")) frozen = 1;
        else if (!strcmp(opt, "--doc-reset")) doc_reset = 1;
        else {
            if (++i >= argc) { fprintf(stderr, "missing value for %s\n", opt); return 1; }
            const char *val = argv[i];
            long x;
            if (!strcmp(opt, "-f")) fn = val;
            else if (!strcmp(opt, "-O")) dump_file = val;
            else if (!strcmp(opt, "--eval")) eval_fn = val;
            else if (!strcmp(opt, "--encode") || !strcmp(opt, "--decode")) {
                if (mode != MEASURE) { fprintf(stderr, "choose one codec mode\n"); return 1; }
                mode = opt[2] == 'e' ? ENCODE : DECODE;
                destination = val;
            } else if (!strcmp(opt, "-T")) {
                char *end;
                gen_temp = strtod(val, &end);
                if (end == val || *end || !isfinite(gen_temp) || gen_temp <= 0) goto bad_value;
            } else if (!strcmp(opt, "-n") && !decimal(val, 0, INT32_MAX, &N)) configured = 1;
            else if (!strcmp(opt, "-k") && !decimal(val, 1, MAXK, &x)) K = (int)x, configured = 1;
            else if (!strcmp(opt, "-t") && !decimal(val, 1, 38, &x)) TB = (int)x, configured = 1;
            else if (!strcmp(opt, "-l") && !decimal(val, 0, 30, &x)) lr_shift = (int)x, configured = 1;
            else if (!strcmp(opt, "-D") && !decimal(val, 0, INT32_MAX, &dump_pos)) { }
            else if (!strcmp(opt, "-g") && !decimal(val, 0, INT32_MAX, &gen_len)) { }
            else {
            bad_value:
                fprintf(stderr, "invalid option/value: %s %s\n", opt, val);
                return 1;
            }
        }
    }
    if (credit == CREDIT_L1 && mode != MEASURE) {
        fprintf(stderr, "--credit-l1 is a prediction experiment only\n");
        return 1;
    }
    if (mode != MEASURE && (standalone || gen_len || dump_file || dump_pos >= 0)) {
        fprintf(stderr, "codec modes do not support generation, dumps, or standalone families\n");
        return 1;
    }
    if (mode == DECODE) {
        if (configured) { fprintf(stderr, "decoder settings come from the archive\n"); return 1; }
        coded = fopen(fn, "rb");
        if (!coded) { perror(fn); return 1; }
        if (biq_header_read(coded, &frame) || frame.size > INT32_MAX || !frame.k ||
            frame.k > MAXK || !frame.tb || frame.tb > 38 || frame.lr_shift > 30 ||
            frame.state > SM_COUNTS || (frame.flags & ~BIQ_FLAG_MASK) || rc_decoder_init(&dec, coded) != RC_OK) {
            fprintf(stderr, "invalid or truncated archive header\n"); return 1;
        }
        N = frame.size;
        K = frame.k;
        TB = frame.tb;
        lr_shift = frame.lr_shift;
        use_sm = frame.state;
        use_word = !!(frame.flags & BIQ_FLAG_WORD);
        use_match = !!(frame.flags & BIQ_FLAG_MATCH);
        use_ind = !!(frame.flags & BIQ_FLAG_INDIRECT);
        flat_gate = !!(frame.flags & BIQ_FLAG_FLAT_GATE);
        no_apm = !!(frame.flags & BIQ_FLAG_NO_APM);
        use_groups = !!(frame.flags & BIQ_FLAG_GROUPS);
        use_long_match = !!(frame.flags & BIQ_FLAG_LONG_MATCH);
        if (frame.flags & BIQ_FLAG_CREDIT_APM) credit = CREDIT_APM;
    }
    if ((credit && (standalone || use_groups)) ||
        (use_long_match && (!use_match || standalone || gen_len || dump_pos >= 0 || dump_file))) {
        fprintf(stderr, "credit requires single-level mixing; long-match requires -m and no generation or dump\n");
        return 1;
    }
    if (N < 0 && mode == MEASURE) N = 1000000;
    if ((standalone && (use_sm || use_word || use_match || use_ind || use_groups)) || K <= use_word + use_match + use_ind) {
        fprintf(stderr, "invalid standalone or family configuration\n"); return 1;
    }
    const unsigned w0 = (unsigned)((65536 / K) * K);
    int lb = 0; while ((1 << lb) < K) lb++;
    if (lr_shift < 0) lr_shift = 14;
    B = TB - lb; if (B < 10) B = 10; if (B > 28) B = 28;

    FILE *f = NULL;
    if (mode != DECODE) {
        f = fopen(fn, "rb");
        if (!f) { perror(fn); return 1; }
        if (fseeko(f, 0, SEEK_END)) { perror("seek input"); return 1; }
        off_t file_size = ftello(f);
        if (file_size < 0 || fseeko(f, 0, SEEK_SET)) { perror("seek input"); return 1; }
        if (N < 0 && file_size > INT32_MAX) { fprintf(stderr, "input exceeds frame size limit\n"); return 1; }
        if (N < 0 || file_size < N) N = (long)file_size;
    }
    if ((mode == MEASURE && !N) || gen_len > INT32_MAX - N) {
        fprintf(stderr, "empty input or excessive generation size\n"); return 1;
    }
    uint64_t table_bytes = ((uint64_t)K << B) * (use_sm ? 1 : 2);
    uint64_t footprint = table_bytes + (uint64_t)N + (uint64_t)gen_len + ((uint64_t)K * 40000) + 24000000;
    if (footprint > UINT64_C(3990000000)) { fprintf(stderr, "configuration exceeds 4 GB memory budget\n"); return 1; }
    long n = N, n_train = N, eval_m = 0;
    if (eval_fn && (mode != MEASURE || standalone)) { fprintf(stderr, "--eval is measure-only\n"); return 1; }
    FILE *ef = NULL;
    if (eval_fn) {
        ef = fopen(eval_fn, "rb");
        if (!ef || fseeko(ef, 0, SEEK_END)) { perror(eval_fn); return 1; }
        eval_m = (long)ftello(ef);
        if (eval_m <= 0 || eval_m > INT32_MAX - n - gen_len || fseeko(ef, 0, SEEK_SET)) { fprintf(stderr, "bad eval size\n"); return 1; }
        n += eval_m;
    }
    unsigned char *buf = malloc((size_t)n + (size_t)gen_len + 64);
    if (!buf) { fprintf(stderr, "oom input history\n"); return 1; }
    if (f && (fread(buf, 1, (size_t)n_train, f) != (size_t)n_train || fclose(f))) {
        fprintf(stderr, "input read/close failed\n"); return 1;
    }
    if (ef) {   /* 训练段截到最后一个完整文档（以 NUL 结尾），保证评分文档的前文与训练无关 */
        while (n_train > 0 && buf[n_train - 1] != 0) n_train--;
        n = n_train + eval_m;
    }
    if (ef && (fread(buf + n_train, 1, (size_t)eval_m, ef) != (size_t)eval_m || fclose(ef))) {
        fprintf(stderr, "eval read/close failed\n"); return 1;
    }
    double eval_loss = 0; long eval_bytes = 0, doc_start = n_train; double t_eval = 0;
    if (doc_reset && (!eval_fn || frozen || use_groups || use_long_match || use_ind)) {
        fprintf(stderr, "--doc-reset needs --eval and excludes --frozen/--two-level/--long-match/-i\n"); return 1;
    }
    void *snap_w = NULL, *snap_apm2 = NULL, *snap_sm = NULL; size_t sz_w = 0, sz_sm = 0;
    uint32_t snap_wcur = 0, snap_wprev = 0;
    KG = K;
    build_families(K);
    if (use_long_match) lm_init(&lm);
    if (use_groups) {
        gm_init(&gm);
        for (int i = 0; i < K; i++)
            group_slot[i] = fam[i].type != 0 ? 2 : fam[i].n <= 3 ? 0 : 1;
    }
    if (use_match && !(mtab = calloc(1u << 22, sizeof *mtab))) { fprintf(stderr, "oom match table\n"); return 1; }
    apm = malloc((size_t)65536 * 33 * sizeof(uint16_t));
    if (!apm) { fprintf(stderr, "oom apm\n"); return 1; }
    for (int c = 0; c < 65536; c++) for (int i = 0; i < 33; i++)
        apm[(size_t)c * 33 + i] = (uint16_t)((i * 4096) / 32);
    apm2 = malloc((size_t)1024 * 33 * sizeof(uint16_t));
    if (!apm2) { fprintf(stderr, "oom apm2\n"); return 1; }
    for (int c = 0; c < 1024; c++) for (int i = 0; i < 33; i++)
        apm2[(size_t)c * 33 + i] = (uint16_t)((i * 4096) / 32);
    size_t tsize = (size_t)1 << B;
    for (int i = 0; i < K; i++) {
        if (use_sm) sm_tab[i] = calloc(tsize, sizeof(uint8_t));
        else tab[i] = calloc(tsize, sizeof(uint16_t));
        if (use_sm ? !sm_tab[i] : !tab[i]) { fprintf(stderr, "oom at %d\n", i); return 1; }
    }
    if (use_sm) {
        sm_init_states(use_sm);
        sm_prob = malloc((size_t)K * 8 * sizeof sm_prior);
        if (!sm_prob) { fprintf(stderr, "oom state probabilities\n"); return 1; }
        for (int i = 0; i < K * 8; i++) memcpy(sm_prob + i * 256, sm_prior, sizeof sm_prior);
    }
    size_t nw_ = (size_t)2048 * 4 * K;
    w = malloc(sizeof(int32_t) * nw_);
    if (!w) { fprintf(stderr, "oom weights\n"); return 1; }
    for (size_t i = 0; i < nw_; i++) w[i] = (int32_t)((1 << 16) / K);  // 初值 = 平均，dot = 平均 st

    for (unsigned n0 = 0; n0 < 256; n0++) for (unsigned n1 = 0; n1 < 256; n1++) {
        unsigned denom = n0 + n1 + 1;
        p_tab[(n1 << 8) | n0] = (uint16_t)((4096 * n1 + 2048 + denom / 2) / denom);
    }

    if (dump_pos >= n) dump_pos = n - 1;
    if (dump_file && dump_pos < 0) { fprintf(stderr, "-O requires -D\n"); return 1; }
    if (mode != MEASURE) biq_crc_init();
    if (mode == ENCODE) {
        frame = (biq_header){ .size = (uint32_t)n, .k = (uint16_t)K, .tb = (uint8_t)TB,
            .lr_shift = (uint8_t)lr_shift, .state = (uint8_t)use_sm,
            .flags = (uint8_t)((use_word ? BIQ_FLAG_WORD : 0) | (use_match ? BIQ_FLAG_MATCH : 0) |
                     (use_ind ? BIQ_FLAG_INDIRECT : 0) | (flat_gate ? BIQ_FLAG_FLAT_GATE : 0) |
                     (no_apm ? BIQ_FLAG_NO_APM : 0) | (use_groups ? BIQ_FLAG_GROUPS : 0) |
                     (use_long_match ? BIQ_FLAG_LONG_MATCH : 0) |
                     (credit == CREDIT_APM ? BIQ_FLAG_CREDIT_APM : 0)) };
        coded = fopen(destination, "wbx");
        if (!coded) { perror(destination); return 1; }
        if (biq_header_write(coded, &frame) || rc_encoder_init(&enc, coded) != RC_OK) goto codec_fail;
    }

    if (standalone) {
        double *lf = calloc(K, sizeof(double));
        if (!lf) { fprintf(stderr, "oom loss measurements\n"); return 1; }
        double t1 = now();
        for (long pos = 0; pos < n; pos++) {
            for (int i = 0; i < K; i++) {
                uint32_t base = 0x811c9dc5u;
                for (int j = 0; j < fam[i].n; j++) {
                    int d = fam[i].off[j];
                    unsigned char c = (pos - d >= 0) ? buf[pos - d] : 0;
                    base = (base ^ (c + 0x9e37u * (j + 1))) * 16777619u;
                }
                int c0 = 1;
                for (int bit = 0; bit < 8; bit++) {
                    int target = (buf[pos] >> (7 - bit)) & 1;
                    uint32_t h = ((base ^ (uint32_t)c0) * 16777619u) >> (32 - B);
                    uint16_t e = tab[i][h];
                    double q = p_tab[e] / 4096.0;
                    lf[i] += -log2(target ? q : 1.0 - q);
                    bucket_learn(i, h, bit, e, (unsigned)target);
                    c0 = (c0 << 1) | target;
                }
            }
        }
        printf("单族独立 bpb（无混合，%ld 字节）：\n", n);
        for (int i = 0; i < K; i++)
            printf("  族%-4d 阶/偏移数 %-3d  bpb=%.4f\n", i, fam[i].n, lf[i] / (double)n);
        printf("总耗时 %.1f s\n", now() - t1);
        return 0;
    }

    if (dump_file) { dump_out = fopen(dump_file, "w"); if (!dump_out) { perror(dump_file); return 1; } }
    double t0 = now(), el = 0, loss = 0;
    uint64_t rng = (uint64_t)(t0 * 1e9) ^ 0xdeadbeefcafeull;
    for (long pos = 0; pos < n + gen_len; pos++) {
        if (pos == n) {
            el = now() - t0;
            fprintf(stderr, "\n--- 生成 %ld 字节（温度 %.2f）---\n", gen_len, gen_temp);
        }
        if (doc_reset && pos == n_train) {
            sz_w = (size_t)2048 * 4 * K * sizeof(int32_t);
            sz_sm = use_sm ? (size_t)K * 8 * sizeof sm_prior : 0;
            snap_w = malloc(sz_w); snap_apm2 = malloc((size_t)1024 * 33 * sizeof(uint16_t));
            snap_sm = sz_sm ? malloc(sz_sm) : NULL;
            if (!snap_w || !snap_apm2 || (sz_sm && !snap_sm)) { fprintf(stderr, "oom snapshot\n"); return 1; }
            memcpy(snap_w, w, sz_w); memcpy(snap_apm2, apm2, (size_t)1024 * 33 * sizeof(uint16_t));
            if (sz_sm) memcpy(snap_sm, sm_prob, sz_sm);
            snap_wcur = wcur; snap_wprev = wprev;
            undo_on = 1;
        } else if (doc_reset && pos > n_train && buf[pos - 1] == 0) {
            undo_rollback();
            memcpy(w, snap_w, sz_w); memcpy(apm2, snap_apm2, (size_t)1024 * 33 * sizeof(uint16_t));
            if (sz_sm) memcpy(sm_prob, snap_sm, sz_sm);
            wcur = snap_wcur; wprev = snap_wprev;
        }
        if (dump_out && pos == dump_pos) { dump_at(buf, pos, dump_out); fclose(dump_out); dump_out = NULL; fprintf(stderr, "dumped at %ld\n", pos); }
        if (use_match) {
            uint32_t hm = 0x811c9dc5u;
            for (int d = 1; d <= 4; d++) hm = (hm ^ (unsigned char)((pos - d >= 0) ? buf[pos - d] : 0)) * 16777619u;
            hm &= (1u << 22) - 1;
            int32_t cand = mtab[hm];
            mactive = 0; mrun = 0; mloc = -1;
            if (eval_fn && pos >= n_train && pos > 0 && buf[pos - 1] == 0) doc_start = pos;
            if (eval_fn && pos == n_train) t_eval = now();
            if (cand > 4 && cand < pos && !(eval_fn && pos >= n_train && cand >= n_train && cand < doc_start)) {
                int ok = 1;
                for (int d = 1; d <= 4; d++) if (buf[pos - d] != buf[cand - d]) { ok = 0; break; }
                if (ok) { mpred = buf[cand]; mactive = 1; mrun = 1; mloc = cand; }
            }
            undo_push(&mtab[hm], 4);
            mtab[hm] = (int32_t)pos;
        }
        if (use_long_match) lm_begin(&lm, buf, pos, mloc);
        uint32_t base[MAXK];
        unsigned prevb = pos > 0 ? buf[pos - 1] : 0;
        unsigned mst = use_match ? (unsigned)((mactive ? 2 : 0) | (mrun >= 4 ? 1 : 0)) : 0u;
        context_bases(buf, pos, base);
        if (pos >= n) {
            int dist[256] = {0};
            double probs[256], sum = 0;
            walk_dist(buf, pos, 1, 0, 0, 256, 1.0, dist, base);
            for (int i = 0; i < 256; i++) {
                double p = dist[i] > 0 ? dist[i] / 1048576.0 : 1e-30;
                probs[i] = gen_temp == 1.0 ? p : pow(p, 1.0 / gen_temp);
                sum += probs[i];
            }
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double r = (rng >> 32) * (sum / 4294967296.0);
            int i = 0;
            while (i < 255 && r >= probs[i]) r -= probs[i++];
            buf[pos] = (unsigned char)i;
        }
        int c0 = 1;
        for (int bit = 0; bit < 8; bit++) {
            int target = mode == DECODE ? 0 : (buf[pos] >> (7 - bit)) & 1;
            int64_t dot = 0, wabs = 0;
            GroupSums groups = {0};
            int widx0 = (((bit << 8) | (c0 & 0xFF)) * 4 * K);
            uint32_t hv[MAXK]; int stv[MAXK], bkt[MAXK]; uint16_t entries[MAXK];
            for (int i = 0; i < K; i++) {
                uint32_t h = ((base[i] ^ (uint32_t)c0) * 16777619u) >> (32 - B);
                hv[i] = h;
                int p_i;
                entries[i] = (uint16_t)bucket_read(i, h, bit, &p_i, &bkt[i]);
                stv[i] = st_tab[p_i];
                int wi = widx0 + bkt[i] * K + i;
                int64_t term = (int64_t)w[wi] * stv[i];
                int64_t weight = w[wi] >= 0 ? w[wi] : -(int64_t)w[wi];
                dot += term;
                wabs += weight;
                if (use_groups) group_add(&groups, i, term, weight);
            }
            dot /= wabs > 0 ? wabs : 1;
            if (dot > 2047) dot = 2047;
            if (dot < -2047) dot = -2047;
            const int p_global = sq_tab[dot + 2048];
            GroupMixerPrediction gpred = {0};
            const int pm = use_groups ? sq_tab[group_predict(&groups, c0, (int)dot, &gpred) + 2048] : p_global;
            unsigned actx = ((unsigned)(c0 & 0xFF) << 8) | prevb;
            uint16_t *ap = apm + (size_t)actx * 33;
            int idx = pm >> 7, frac = pm & 127;
            if (idx > 31) { idx = 31; frac = 127; }
            int refined = (ap[idx] * (128 - frac) + ap[idx + 1] * frac) >> 7;
            int pf = no_apm ? pm : ((pm + 3 * refined) >> 2);
            if (pf < 1) pf = 1;
            if (pf > 4095) pf = 4095;
            unsigned actx2 = ((unsigned)(c0 & 0xFF) << 2) | mst;
            uint16_t *ap2 = apm2 + (size_t)actx2 * 33;
            int idx2 = pf >> 7, frac2 = pf & 127;
            if (idx2 > 31) { idx2 = 31; frac2 = 127; }
            int r2 = (ap2[idx2] * (128 - frac2) + ap2[idx2 + 1] * frac2) >> 7;
            int pf2 = no_apm ? pf : ((pf + r2) >> 1);
            if (pf2 < 1) pf2 = 1;
            if (pf2 > 4095) pf2 = 4095;
            unsigned lm_slot = 0;
            int used = use_long_match ? lm_predict(&lm, (unsigned)bit, (unsigned)c0, (unsigned)pf2, &lm_slot) : pf2;
            if (mode == ENCODE) {
                if (rc_encode_bit(&enc, (unsigned)used, target) != RC_OK) goto codec_fail;
            } else if (mode == DECODE) {
                if (rc_decode_bit(&dec, (unsigned)used, &target) != RC_OK) goto codec_fail;
            } else if (pos < n) {
                double q = used / 4096.0;
                double bl = -log2(target ? q : 1.0 - q);
                if (pos < n_train) loss += bl;
                else if (buf[pos] != 0) eval_loss += bl;
            }
            const int learn = !(frozen && pos >= n_train);
            if (!learn) { c0 = (c0 << 1) | target; continue; }
            if (lm_slot) lm_learn(&lm, lm_slot, (unsigned)target);
            int goal = target << 12;
            int err = goal - p_global;
            if (credit == CREDIT_APM) {
                err = credit_apm_error(p_global, pf2, ap[idx + 1] - ap[idx], ap2[idx2 + 1] - ap2[idx2],
                                       target, no_apm, (uint64_t)wabs, w0);
            }
            undo_push(&ap[idx], 2); undo_push(&ap[idx + 1], 2);
            ap[idx] = (uint16_t)(ap[idx] + ((goal - ap[idx]) >> 6));
            ap[idx + 1] = (uint16_t)(ap[idx + 1] + ((goal - ap[idx + 1]) >> 6));
            ap2[idx2] = (uint16_t)(ap2[idx2] + ((goal - ap2[idx2]) >> 6));
            ap2[idx2 + 1] = (uint16_t)(ap2[idx2 + 1] + ((goal - ap2[idx2 + 1]) >> 6));
            if (use_groups) gm_learn(&gm, &gpred, pm, target);
            for (int i = 0; i < K; i++) {
                int wi = widx0 + bkt[i] * K + i;
                int direction = credit ? credit_direction(stv[i], w[wi], (int)dot) : stv[i];
                int product = err * direction;
                int step = credit == CREDIT_APM && lr_shift
                    ? gm_round_shift(product, (unsigned)lr_shift) : product >> lr_shift;
                int32_t nw = w[wi] + step;
                if (nw > (1 << 18)) nw = 1 << 18;
                if (nw < -(1 << 18)) nw = -(1 << 18);
                w[wi] = nw;
                bucket_learn(i, hv[i], bit, entries[i], (unsigned)target);
            }
            c0 = (c0 << 1) | target;
        }
        if (mode == DECODE) buf[pos] = (unsigned char)c0;
        unsigned char ch = buf[pos];
        if (eval_fn && pos >= n_train && ch) eval_bytes++;
        if (use_long_match) lm_end(&lm, ch);
        if (mode != MEASURE) crc = biq_crc_byte(crc, ch);
        if (use_ind && pos > 0) {
            hist1[prevb] = (hist1[prevb] << 8) | ch;
            unsigned p2 = pos > 1 ? ((unsigned)buf[pos - 2] << 8 | prevb) : 0;
            hist2[p2] = (hist2[p2] << 8) | ch;
        }
        int isw = ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9'));
        if (isw) {
            uint32_t lc = (ch >= 'A' && ch <= 'Z') ? (uint32_t)(ch - 'A' + 'a') : (uint32_t)ch;
            wcur = wcur * 131u + lc + 1u;
            if (wctxlen < 60) wctx[wctxlen++] = (char)lc;
        } else {
            if (wcur) { wprev = wcur; wcur = 0; }
            wctxlen = 0;
        }
        if (pos >= n && fputc(ch, stdout) == EOF) { perror("generation output"); return 1; }
    }
    if (mode != MEASURE) {
        off_t archive_size;
        if (mode == ENCODE) {
            if (rc_encoder_finish(&enc) != RC_OK || biq_write_u32(coded, ~crc)) goto codec_fail;
            archive_size = ftello(coded);
        } else {
            uint32_t expected;
            if (rc_decoder_finish(&dec) != RC_OK || biq_read_u32(coded, &expected) || expected != ~crc)
                goto codec_fail;
            archive_size = ftello(coded);
            if (fgetc(coded) != EOF || ferror(coded)) goto codec_fail;
        }
        if (archive_size < 0 || fclose(coded)) goto codec_fail;
        if (mode == DECODE) {
            FILE *decoded = fopen(destination, "wbx");
            if (!decoded) { perror(destination); return 1; }
            if (fwrite(buf, 1, (size_t)n, decoded) != (size_t)n || fclose(decoded)) goto codec_fail;
        }
        el = now() - started;
        fprintf(stderr, "%s input_bytes=%ld archive_bytes=%jd actual_bpb=%.6f wall_s=%.4f MB/s=%.4f\n",
                mode == ENCODE ? "encode" : "decode", n, (intmax_t)archive_size,
                n ? 8.0 * archive_size / n : 0, el, n / el / 1e6);
        return 0;
    }
    if (!gen_len) el = now() - t0;
    if (eval_fn) {
        double te = now() - t_eval;
        fprintf(stdout, "EVAL file=%s train_bytes=%ld eval_text_bytes=%ld eval_bpb=%.4f mode=%s eval_s=%.2f us_per_byte=%.3f\n",
                eval_fn, n_train, eval_bytes, eval_loss / (double)eval_bytes, frozen ? "frozen" : doc_reset ? "doc-reset" : "online",
                te, 1e6 * te / (double)eval_m);
        n = n_train;
    }
    FILE *summary = gen_len ? stderr : stdout;
    fprintf(summary, "K=%-4d B=%-2d 总表项=2^%d  %8ld 字节  bpb=%.4f  %.1f s  %.2f MB/s  state=%s  mix=%s  credit=%s  long_match=%d\n",
            K, B, TB, n, loss / (double)n, el, n / el / 1e6,
            use_sm == SM_SUFFIX ? "suffix" : use_sm == SM_COUNTS ? "decay" : "count16",
            use_groups ? "two-level" : "single", credit == CREDIT_APM ? "apm" : credit == CREDIT_L1 ? "l1" : "legacy",
            use_long_match);
    if (gen_len && fflush(stdout) == EOF) { perror("generation output"); return 1; }
    return 0;
codec_fail:
    fprintf(stderr, "codec error: I/O failure, malformed archive, or checksum mismatch\n");
    return 1;
}
