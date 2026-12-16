/* bitslice_fwd_avx2.c -- real bit-sliced forward with AVX2 4-row linear blocks.
 * Same architecture as bitslice_fwd.c (H=64 L=6 hard attention, ctx bytes), but
 * qkv/o/fc1/fc2/head use interleaved 4-row blocks + 256-bit popcount.
 * Build: cc -O3 -march=native -o tmp/bitslice_fwd_avx2_branchless_3bit projects/a00-bitspec/src/bitslice_fwd_avx2_branchless_3bit.c
 * Run:   taskset -c 23 tmp/bitslice_fwd_avx2_branchless_3bit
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
static uint64_t Wqkv[L][48][1][4][3];
static uint64_t Wo[L][16][1][4][3];
static uint64_t W1[L][64][1][4][3];
static uint64_t W2[L][16][4][4][3];   /* block, word, lane */
static uint64_t Whead[64][1][4][3];
static uint64_t Emb[256];
static uint16_t Kc[L][HEADS][CTX], Vc[L][HEADS][CTX];
static uint64_t rng=0x9E3779B97F4A7C15ull;
static uint64_t next(void){ rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng; }

static void init(void){
    for(int l=0;l<L;l++){
        for(int b=0;b<48;b++) for(int j=0;j<4;j++) for(int q=0;q<3;q++) Wqkv[l][b][0][j][q]=next();
        for(int b=0;b<16;b++) for(int j=0;j<4;j++) for(int q=0;q<3;q++) Wo[l][b][0][j][q]=next();
        for(int b=0;b<64;b++) for(int j=0;j<4;j++) for(int q=0;q<3;q++) W1[l][b][0][j][q]=next();
        for(int b=0;b<16;b++) for(int w=0;w<4;w++) for(int j=0;j<4;j++) for(int q=0;q<3;q++) W2[l][b][w][j][q]=next();
    }
    for(int b=0;b<64;b++) for(int j=0;j<4;j++) for(int q=0;q<3;q++) Whead[b][0][j][q]=next();
    for(int i=0;i<256;i++) Emb[i]=next();
    memset(Kc,0,sizeof(Kc)); memset(Vc,0,sizeof(Vc));
}

/* run a linear layer of nblocks 4-row blocks, one word per row, threshold */
static inline void lin1(const uint64_t W[][1][4][3], int nblocks, uint64_t x, uint64_t *out, int thresh){
    __m256i av=_mm256_set1_epi64x((long long)x);
    __m256i th=_mm256_set1_epi64x((long long)(thresh-1));
    unsigned char *ob=(unsigned char*)out;
    for(int b=0;b<nblocks;b++){
        __m256i v0=_mm256_loadu_si256((const __m256i*)W[b][0][0]);
        __m256i v1=_mm256_loadu_si256((const __m256i*)W[b][0][1]);
        __m256i v2=_mm256_loadu_si256((const __m256i*)W[b][0][2]);
        __m256i sv=_mm256_add_epi64(_mm256_add_epi64(pc256(_mm256_and_si256(v0,av)),_mm256_slli_epi64(pc256(_mm256_and_si256(v1,av)),1)),_mm256_slli_epi64(pc256(_mm256_and_si256(v2,av)),2));
        int m=_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(sv,th)));
        ob[b>>1] |= (unsigned char)(m<<((b&1)*4));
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
        lin1(Wqkv[l],48,x,qkv,112);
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
        uint64_t o=0; lin1(Wo[l],16,attn,&o,112); x^=o;
        uint64_t h1[4]={0,0,0,0};
        lin1(W1[l],64,x,h1,112);
        uint64_t h2=0;
        {
        __m256i th2=_mm256_set1_epi64x(447);
        __m256i accv=_mm256_setzero_si256();
        for(int b=0;b<16;b++){
            __m256i accv=_mm256_setzero_si256();
            for(int w=0;w<4;w++){
                __m256i hv=_mm256_set1_epi64x((long long)h1[w]);
                __m256i v0=_mm256_loadu_si256((const __m256i*)W2[l][b][w][0]);
                __m256i v1=_mm256_loadu_si256((const __m256i*)W2[l][b][w][1]);
                __m256i v2=_mm256_loadu_si256((const __m256i*)W2[l][b][w][2]);
                accv=_mm256_add_epi64(accv,_mm256_add_epi64(_mm256_add_epi64(pc256(_mm256_and_si256(v0,hv)),_mm256_slli_epi64(pc256(_mm256_and_si256(v1,hv)),1)),_mm256_slli_epi64(pc256(_mm256_and_si256(v2,hv)),2)));
            }
            int m=_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(accv,th2)));
            h2 |= (uint64_t)m << (b*4);
        }
        }
        x^=h2;
    }
    int best=0,bs=-1;
    for(int b=0;b<64;b++){
        __m256i av=_mm256_set1_epi64x((long long)x);
        __m256i vv=_mm256_loadu_si256((const __m256i*)Whead[b][0]);
        uint64_t s[4]; _mm256_storeu_si256((__m256i*)s,pc256(_mm256_and_si256(vv,av)));
        for(int j=0;j<4;j++) if((int)s[j]>bs){bs=(int)s[j];best=b*4+j;}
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
    printf("bytes=%d time=%.4fs  %.3f us/byte  (AVX2 branchless LIVE 3bit, hard attention, H=%d L=%d ctx=%d) hash=%016llx\n",
           nbytes,t,t/nbytes*1e6,H,L,CTX,(unsigned long long)hash);
    printf("budget hard 4.71 / margin10%% 4.24: %s\n", t/nbytes*1e6<=4.24?"PASS":"CHECK");
    (void)sink;
    return 0;
}
