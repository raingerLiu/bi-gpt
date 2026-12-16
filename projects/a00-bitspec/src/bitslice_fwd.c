/* bitslice_fwd.c -- real bit-sliced byte-level forward, H=64 L=6, hard binary attention.
 *
 * Architecture (design choice for the probe):
 *   byte embedding 64 bits
 *   per layer: qkv 3*64 rows (q/k/v 16 bits per head), hard attention (argmax popcount
 *   of q & cached k, output = cached v), o 64 rows, MLP 4H -> H (fc1 256 rows,
 *   fc2 64 rows x 4 words), XOR residual between sublayers
 *   256-way byte head.
 * Everything is integer/bit ops; no float. This measures the real forward cost
 * including attention, to check PR-1 (H64/L6 budget 4.71us, margin 4.24us).
 *
 * Build: cc -O3 -march=native -o tmp/bitslice_fwd projects/a00-bitspec/src/bitslice_fwd.c
 * Run:   taskset -c 23 tmp/bitslice_fwd
 */
#include "fineweb.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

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
static inline int pc(uint64_t x){ return __builtin_popcountll(x); }
static inline int setbit(int bit){ return bit!=0; }

static uint64_t Wqkv[L][192];
static uint64_t Wo[L][64];
static uint64_t W1[L][MLP];
static uint64_t W2[L][H][4];      /* 64 rows, each 256 bits = 4 words */
static uint64_t Whead[VOC];
static uint64_t Emb[256];
static uint16_t Kc[L][HEADS][CTX];
static uint16_t Vc[L][HEADS][CTX];

static uint64_t rng=0x9E3779B97F4A7C15ull;
static uint64_t next(void){ rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng; }

static void init(void){
    for (int l=0;l<L;l++){ for(int r=0;r<192;r++) Wqkv[l][r]=next(); for(int r=0;r<64;r++) Wo[l][r]=next();
        for(int r=0;r<MLP;r++) W1[l][r]=next(); for(int r=0;r<H;r++) for(int w=0;w<4;w++) W2[l][r][w]=next(); }
    for(int r=0;r<VOC;r++) Whead[r]=next();
    for(int i=0;i<256;i++) Emb[i]=next();
    memset(Kc,0,sizeof(Kc)); memset(Vc,0,sizeof(Vc));
}

/* one byte forward; returns predicted byte, updates caches at pos */
static inline int fwd(int byte, int pos){
    uint64_t x=Emb[byte];
    uint16_t q[HEADS],k[HEADS],v[HEADS];
    for (int l=0;l<L;l++){
        for(int h=0;h<HEADS;h++){q[h]=0;k[h]=0;v[h]=0;}
        for(int r=0;r<192;r++){
            int bit = pc(Wqkv[l][r] & x) >= 32;
            int part = r/64, idx=r%64, h=idx/DH, d=idx%DH;
            if (part==0) q[h] |= (uint16_t)(bit<<d);
            else if (part==1) { k[h] |= (uint16_t)(bit<<d); }
            else v[h] |= (uint16_t)(bit<<d);
        }
        uint64_t attn=0;
        for(int h=0;h<HEADS;h++){
            Kc[l][h][pos]=k[h]; Vc[l][h][pos]=v[h];
            int best=0, bs=-1;
            for(int p=0;p<CTX;p++){
                int s=pc((uint64_t)(q[h]&Kc[l][h][p]));
                if (s>bs){bs=s;best=p;}
            }
            attn |= (uint64_t)Vc[l][h][best] << (h*DH);
        }
        uint64_t o=0;
        for(int r=0;r<H;r++){ int bit=pc(Wo[l][r]&attn)>=32; o |= (uint64_t)bit<<r; }
        x ^= o;
        uint64_t h1[4]={0,0,0,0};
        for(int r=0;r<MLP;r++){
            int bit=pc(W1[l][r]&x)>=32;
            h1[r>>6] |= (uint64_t)bit<<(r&63);
        }
        uint64_t h2=0;
        for(int r=0;r<H;r++){
            int acc=0;
            for(int w=0;w<4;w++) acc += pc(W2[l][r][w]&h1[w]);
            int bit=acc>=128;
            h2 |= (uint64_t)bit<<r;
        }
        x ^= h2;
    }
    int best=0, bs=-1;
    for(int r=0;r<VOC;r++){ int s=pc(Whead[r]&x); if(s>bs){bs=s;best=r;} }
    return best;
}

int main(int argc,char**argv){
    init();
    int nbytes=300000;
    unsigned char *buf=malloc(nbytes);
    FILE *f=open_dev100();
    if(!f){ perror("dev100.bin"); return 1; }
    int got=fread(buf,1,nbytes,f); fclose(f);
    if(got<nbytes) nbytes=got;
    /* warm cache */
    int pos=0; for(int i=0;i<CTX;i++){ (void)fwd(buf[i%nbytes],pos); pos=(pos+1)&(CTX-1); }
    double t0=now(); unsigned sink=0; int correct=0; uint64_t hash=1469598103934665603ull;
    for(int i=0;i<nbytes;i++){
        int pred=fwd(buf[i],pos); pos=(pos+1)&(CTX-1);
        sink += (unsigned)pred;
        if(i+1<nbytes) correct += (pred==buf[i+1]);
        hash^=(unsigned char)pred; hash*=1099511628211ull;
    }
    double t=now()-t0;
    printf("bytes=%d time=%.4fs  %.3f us/byte  (scalar linear, hard attention, H=%d L=%d ctx=%d) hash=%016llx\n",
           nbytes,t,t/nbytes*1e6,H,L,CTX,(unsigned long long)hash);
    printf("sanity: next-byte hit %.2f%% (random weights; not quality)\n",100.0*correct/(nbytes-1));
    printf("budget hard 4.71 / margin10%% 4.24: %s\n", t/nbytes*1e6<=4.24?"PASS":"CHECK");
    (void)sink;
    return 0;
}
