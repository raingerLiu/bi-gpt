/* bitgemv2.c -- bit-serial row probe: 1-bit popcount vs 2-bit (UINT2) weights.
 *
 * Layout: weights are stored in blocks of 4 rows: block -> word -> 4 lanes.
 * One AVX2 256-bit load gets one 64-bit word of 4 consecutive rows.
 * All arithmetic is integer.
 *
 * Build: cc -O3 -march=native -o tmp/bitgemv2 shared/bitops/bitgemv2.c
 * Run:   taskset -c 23 tmp/bitgemv2 check && taskset -c 23 tmp/bitgemv2 bench
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

static volatile unsigned v_sink;
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + t.tv_nsec*1e-9; }

static inline __m256i popcnt256(__m256i v){
    const __m256i lo = _mm256_set1_epi8(0x0f);
    const __m256i lut = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    __m256i a = _mm256_and_si256(v, lo);
    __m256i b = _mm256_and_si256(_mm256_srli_epi16(v, 4), lo);
    __m256i pc = _mm256_add_epi8(_mm256_shuffle_epi8(lut, a), _mm256_shuffle_epi8(lut, b));
    return _mm256_sad_epu8(pc, _mm256_setzero_si256());
}

typedef struct { uint64_t *b1, *w0, *w1; int rows, words; } W;

/* index of block b, word wi, lane j */
static inline size_t idx(const W*w,int b,int wi,int j){ return (((size_t)b*w->words + wi)*4 + j); }

static void gen(W *w, int rows, int words){
    w->rows=rows; w->words=words;
    size_t n=(size_t)(rows/4)*words*4;
    w->b1=malloc(n*8); w->w0=malloc(n*8); w->w1=malloc(n*8);
    uint64_t s=0x9E3779B97F4A7C15ull;
    for (size_t i=0;i<n;i++){
        s^=s<<13; s^=s>>7; s^=s<<17; w->b1[i]=s;
        s^=s<<13; s^=s>>7; s^=s<<17; w->w0[i]=s;
        s^=s<<13; s^=s>>7; s^=s<<17; w->w1[i]=s;
    }
}

/* correctness: compare vector result of one block to scalar popcount for each lane */
static void check_layout(void){
    W w; w.rows=8; w.words=2; gen(&w,8,2);
    uint64_t A[2]={0x0f0f3333cccc5555ull,0x123456789abcdef0ull};
    for (int b=0;b<2;b++){
        for (int wi=0; wi<2; wi++){
            __m256i av=_mm256_set1_epi64x((long long)A[wi]);
            __m256i v1=_mm256_loadu_si256((const __m256i*)(w.w1 + b*w.words*4 + wi*4));
            __m256i v0=_mm256_loadu_si256((const __m256i*)(w.w0 + b*w.words*4 + wi*4));
            uint64_t s1[4], s0[4];
            _mm256_storeu_si256((__m256i*)s1, popcnt256(_mm256_and_si256(v1,av)));
            _mm256_storeu_si256((__m256i*)s0, popcnt256(_mm256_and_si256(v0,av)));
            for (int j=0;j<4;j++){
                int e1=__builtin_popcountll(w.w1[idx(&w,b,wi,j)]&A[wi]);
                int e0=__builtin_popcountll(w.w0[idx(&w,b,wi,j)]&A[wi]);
                if ((int)s1[j]!=e1 || (int)s0[j]!=e0){ printf("LAYOUT CHECK FAIL b=%d wi=%d j=%d\n",b,wi,j); exit(1); }
            }
        }
    }
    free(w.b1); free(w.w0); free(w.w1);
    printf("CHECK ok: interleaved 4-row blocks == scalar popcount\n");
}

static double bench_bit1(W*w,const uint64_t*A,int reps){
    double t0=now(); long nrows=0;
    for (int r=0;r<reps;r++){
        for (int b=0;b<w->rows/4;b++){
            for (int wi=0;wi<w->words;wi++){
                __m256i v=_mm256_loadu_si256((const __m256i*)(w->b1 + ((size_t)b*w->words+wi)*4));
                __m256i av=_mm256_set1_epi64x((long long)A[wi]);
                uint64_t s[4];
                _mm256_storeu_si256((__m256i*)s, popcnt256(_mm256_and_si256(v,av)));
                v_sink += (unsigned)(s[0]+s[1]+s[2]+s[3]);
            }
            nrows += 4;
        }
    }
    double t=now()-t0;
    return t/(double)nrows*1e9;
}

static double bench_w2a1(W*w,const uint64_t*A,int reps){
    double t0=now(); long nrows=0;
    for (int r=0;r<reps;r++){
        for (int b=0;b<w->rows/4;b++){
            for (int wi=0;wi<w->words;wi++){
                __m256i av=_mm256_set1_epi64x((long long)A[wi]);
                __m256i v0=_mm256_loadu_si256((const __m256i*)(w->w0 + ((size_t)b*w->words+wi)*4));
                __m256i v1=_mm256_loadu_si256((const __m256i*)(w->w1 + ((size_t)b*w->words+wi)*4));
                uint64_t s0[4], s1[4];
                _mm256_storeu_si256((__m256i*)s0, popcnt256(_mm256_and_si256(v0,av)));
                _mm256_storeu_si256((__m256i*)s1, popcnt256(_mm256_and_si256(v1,av)));
                v_sink += (unsigned)(2*s1[0]+s0[0]+2*s1[1]+s0[1]+2*s1[2]+s0[2]+2*s1[3]+s0[3]);
            }
            nrows += 4;
        }
    }
    double t=now()-t0;
    return t/(double)nrows*1e9;
}

static double bench_w2a2(W*w,const uint64_t*A1,const uint64_t*A0,int reps){
    double t0=now(); long nrows=0;
    for (int r=0;r<reps;r++){
        for (int b=0;b<w->rows/4;b++){
            for (int wi=0;wi<w->words;wi++){
                __m256i a1=_mm256_set1_epi64x((long long)A1[wi]);
                __m256i a0=_mm256_set1_epi64x((long long)A0[wi]);
                __m256i v0=_mm256_loadu_si256((const __m256i*)(w->w0 + ((size_t)b*w->words+wi)*4));
                __m256i v1=_mm256_loadu_si256((const __m256i*)(w->w1 + ((size_t)b*w->words+wi)*4));
                uint64_t s11[4],s10[4],s01[4],s00[4];
                _mm256_storeu_si256((__m256i*)s11, popcnt256(_mm256_and_si256(v1,a1)));
                _mm256_storeu_si256((__m256i*)s10, popcnt256(_mm256_and_si256(v1,a0)));
                _mm256_storeu_si256((__m256i*)s01, popcnt256(_mm256_and_si256(v0,a1)));
                _mm256_storeu_si256((__m256i*)s00, popcnt256(_mm256_and_si256(v0,a0)));
                v_sink += (unsigned)(4*s11[0]+2*s10[0]+2*s01[0]+s00[0]);
            }
            nrows += 4;
        }
    }
    double t=now()-t0;
    return t/(double)nrows*1e9;
}

int main(int argc, char **argv){
    if (argc<2){ printf("usage: %s check|bench\n", argv[0]); return 0; }
    if (!strcmp(argv[1],"check")){ check_layout(); return 0; }
    int reps=3000;
    struct { int H, L; long rows; } cases[] = { {64,6,4864},{64,9,7168},{128,6,9472} };
    printf("# bitgemv2 probe 2026-12-09: single thread, AVX2 4-row blocks, integer only\n");
    printf("# rows/byte = L*12H + 256 (256-way byte head); ns/row includes all words of the row\n");
    printf("# variant H  L  rows  ns/row  us/byte  hard4.71  margin4.24\n");
    for (int c=0;c<3;c++){
        int H=cases[c].H, L=cases[c].L, words=H/64;
        W w; gen(&w, cases[c].rows, words);
        uint64_t *A=malloc(words*8), *A1=malloc(words*8), *A0=malloc(words*8);
        for (int i=0;i<words;i++){ A[i]=0x9E3779B97F4A7C15ull+i; A1[i]=0x0F0F3333CCCC5555ull+i; A0[i]=0x555533330F0F00FFull+i; }
        double b1=bench_bit1(&w,A,reps);
        double w21=bench_w2a1(&w,A,reps);
        double w22=bench_w2a2(&w,A1,A0,reps);
        double rows=(double)cases[c].rows;
        printf("bit1  %3d %2d %5ld  %6.3f  %7.3f   %s  %s\n", H,L,cases[c].rows,b1, rows*b1/1000.0, rows*b1/1000.0<4.71?"yes":"NO", rows*b1/1000.0<4.24?"yes":"NO");
        printf("w2a1  %3d %2d %5ld  %6.3f  %7.3f   %s  %s\n", H,L,cases[c].rows,w21, rows*w21/1000.0, rows*w21/1000.0<4.71?"yes":"NO", rows*w21/1000.0<4.24?"yes":"NO");
        printf("w2a2  %3d %2d %5ld  %6.3f  %7.3f   %s  %s\n", H,L,cases[c].rows,w22, rows*w22/1000.0, rows*w22/1000.0<4.71?"yes":"NO", rows*w22/1000.0<4.24?"yes":"NO");
        free(w.b1); free(w.w0); free(w.w1); free(A); free(A1); free(A0);
    }
    printf("sink %u\n",(unsigned)v_sink);
    return 0;
}
