/* bitslice_fwd_avx2.c -- real bit-sliced forward with AVX2 4-row linear blocks.
 * Same architecture as bitslice_fwd.c (H=64 L=6 hard attention, ctx bytes), but
 * qkv/o/fc1/fc2/head use interleaved 4-row blocks + 256-bit popcount.
 * Build: cc -O3 -march=native -o tmp/bitslice_fwd_instrumented_2bit projects/a00-bitspec/src/bitslice_fwd_instrumented_2bit.c
 * Run:   taskset -c 23 tmp/bitslice_fwd_instrumented_2bit
 */
#include "fineweb.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

#define H 64
#ifndef L
#define L 6
#endif
#define HEADS 4
#define DH 16
#ifndef CTX
#define CTX 64
#endif
#define MLP 256
#define VOC 256

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static inline __m256i pc256(__m256i v){
    const __m256i lo=_mm256_set1_epi8(0x0f);
    const __m256i lut=_mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    __m256i a=_mm256_and_si256(v,lo), b=_mm256_and_si256(_mm256_srli_epi16(v,4),lo);
    __m256i p=_mm256_add_epi8(_mm256_shuffle_epi8(lut,a),_mm256_shuffle_epi8(lut,b));
    return _mm256_sad_epu8(p,_mm256_setzero_si256());
}
/* block layout: W[block][word][lane] */
static uint64_t Wqkv[L][48][1][4][2];
static uint64_t Wo[L][16][1][4][2];
static uint64_t W1[L][64][1][4][2];
static uint64_t W2[L][16][4][4][2];   /* block, word, lane, plane */
static uint64_t Whead[64][1][4][2];
static uint64_t Emb[256];
static uint16_t Kc[L][HEADS][CTX], Vc[L][HEADS][CTX];
static unsigned long C_qkv=0,C_attn=0,C_o=0,C_h1=0,C_h2=0,C_steps=0;
static uint64_t rng=0x9E3779B97F4A7C15ull;
static uint64_t next(void){ rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng; }

static void init(void){
    for(int l=0;l<L;l++){
        for(int b=0;b<48;b++) for(int j=0;j<4;j++) for(int q=0;q<2;q++) Wqkv[l][b][0][j][q]=next();
        for(int b=0;b<16;b++) for(int j=0;j<4;j++) for(int q=0;q<2;q++) Wo[l][b][0][j][q]=next();
        for(int b=0;b<64;b++) for(int j=0;j<4;j++) for(int q=0;q<2;q++) W1[l][b][0][j][q]=next();
        for(int b=0;b<16;b++) for(int w=0;w<4;w++) for(int j=0;j<4;j++) for(int q=0;q<2;q++) W2[l][b][w][j][q]=next();
    }
    for(int b=0;b<64;b++) for(int j=0;j<4;j++) for(int q=0;q<2;q++) Whead[b][0][j][q]=next();
    for(int i=0;i<256;i++) Emb[i]=next();
    memset(Kc,0,sizeof(Kc)); memset(Vc,0,sizeof(Vc));
}

/* run a linear layer of nblocks 4-row blocks, one word per row, threshold */
static inline void lin1(const uint64_t W[][1][4][2], int nblocks, uint64_t x, uint64_t *out, int thresh){
    __m256i av=_mm256_set1_epi64x((long long)x);
    for(int b=0;b<nblocks;b++){
        __m256i v0=_mm256_loadu_si256((const __m256i*)W[b][0][0]);
        __m256i v1=_mm256_loadu_si256((const __m256i*)W[b][0][1]);
        uint64_t s0[4],s1[4];
        _mm256_storeu_si256((__m256i*)s0, pc256(_mm256_and_si256(v0,av)));
        _mm256_storeu_si256((__m256i*)s1, pc256(_mm256_and_si256(v1,av)));
        for(int j=0;j<4;j++){ int acc=(int)(2*s1[j]+s0[j]); if(acc>=thresh){ int bit=b*4+j; out[bit>>6] |= (uint64_t)1<<(bit&63); } }
    }
}
static inline uint64_t get16(const uint64_t *bits, int pos){ /* pos multiple of 16 */
    int w=pos>>6, sh=pos&63; uint64_t v=bits[w]>>sh;
    if(sh>48) v |= bits[w+1]<<(64-sh);
    return v & 0xffff;
}
static inline int fwd(int byte,int pos){
    uint64_t x=Emb[byte];
    for(int l=0;l<L;l++){
        uint64_t qkv[3]={0,0,0};
        lin1(Wqkv[l],48,x,qkv,64);
        C_steps++; for(int z=0;z<3;z++) C_qkv+=__builtin_popcountll(qkv[z]);
        uint64_t attn=0;
        for(int h=0;h<HEADS;h++){
            uint16_t q=(uint16_t)get16(qkv,h*16);
            uint16_t k=(uint16_t)get16(qkv,64+h*16);
            uint16_t v=(uint16_t)get16(qkv,128+h*16);
            Kc[l][h][pos]=k; Vc[l][h][pos]=v;
            int best=0,bs=-1;
            for(int p=0;p<CTX;p++){ int s=__builtin_popcount((unsigned)(q&Kc[l][h][p])); if(s>bs){bs=s;best=p;} }
            attn |= (uint64_t)Vc[l][h][best] << (h*DH);
        }
        C_attn+=__builtin_popcountll(attn);
        uint64_t o=0; lin1(Wo[l],16,attn,&o,64); x^=o; C_o+=__builtin_popcountll(o);
        uint64_t h1[4]={0,0,0,0};
        lin1(W1[l],64,x,h1,64);
        for(int z=0;z<4;z++) C_h1+=__builtin_popcountll(h1[z]);
        uint64_t h2=0;
        for(int b=0;b<16;b++){
            int acc[4]={0,0,0,0};
            for(int w=0;w<4;w++){
                __m256i hv=_mm256_set1_epi64x((long long)h1[w]);
                __m256i v0=_mm256_loadu_si256((const __m256i*)W2[l][b][w][0]);
                __m256i v1=_mm256_loadu_si256((const __m256i*)W2[l][b][w][1]);
                uint64_t s0[4],s1[4];
                _mm256_storeu_si256((__m256i*)s0,pc256(_mm256_and_si256(v0,hv)));
                _mm256_storeu_si256((__m256i*)s1,pc256(_mm256_and_si256(v1,hv)));
                for(int j=0;j<4;j++) acc[j]+= (int)(2*s1[j]+s0[j]);
            }
            for(int j=0;j<4;j++) if(acc[j]>=256){ int bit=b*4+j; h2 |= (uint64_t)1<<bit; }
        }
        x^=h2; C_h2+=__builtin_popcountll(h2);
    }
    int best=0,bs=-1;
    for(int b=0;b<64;b++){
        __m256i av=_mm256_set1_epi64x((long long)x);
        __m256i v0=_mm256_loadu_si256((const __m256i*)Whead[b][0][0]);
        __m256i v1=_mm256_loadu_si256((const __m256i*)Whead[b][0][1]);
        uint64_t s0[4],s1[4];
        _mm256_storeu_si256((__m256i*)s0,pc256(_mm256_and_si256(v0,av)));
        _mm256_storeu_si256((__m256i*)s1,pc256(_mm256_and_si256(v1,av)));
        for(int j=0;j<4;j++){ int acc=(int)(2*s1[j]+s0[j]); if(acc>bs){bs=acc;best=b*4+j;} }
    }
    return best;
}
int main(void){
    init();
    int nbytes=300000;
    unsigned char *buf=malloc(nbytes);
    FILE *f=open_dev100(); if(!f){perror("dev100");return 1;}
    int got=fread(buf,1,nbytes,f); fclose(f); if(got<nbytes) nbytes=got;
    int pos=0; for(int i=0;i<CTX;i++){ (void)fwd(buf[i%nbytes],pos); pos=(pos+1)&(CTX-1); }
    double t0=now(); unsigned sink=0; uint64_t hash=1469598103934665603ull;
    for(int i=0;i<nbytes;i++){
        int pred=fwd(buf[i],pos); pos=(pos+1)&(CTX-1);
        sink+= (unsigned)pred; hash^=(unsigned char)pred; hash*=1099511628211ull;
    }
    double t=now()-t0;
    printf("bytes=%d time=%.4fs  %.3f us/byte  (AVX2 linear, hard attention, H=%d L=%d ctx=%d) hash=%016llx\n",
           nbytes,t,t/nbytes*1e6,H,L,CTX,(unsigned long long)hash);
    printf("budget hard 4.71 / margin10%% 4.24: %s\n", t/nbytes*1e6<=4.24?"PASS":"CHECK");
    (void)sink; printf("steps=%lu  set-bits/step: qkv=%.3f attn=%.3f o=%.3f h1=%.3f h2=%.3f\n", C_steps, (double)C_qkv/C_steps, (double)C_attn/C_steps, (double)C_o/C_steps, (double)C_h1/C_steps, (double)C_h2/C_steps);
    return 0;
}
