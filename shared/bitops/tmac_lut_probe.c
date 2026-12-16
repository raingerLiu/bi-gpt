/* tmac_lut_probe.c -- T-MAC-style LUT vs popcount for our binary-activation model.
 *
 * T-MAC targets int8 activations x low-bit weights via table lookup. Our delivery
 * model has binary activations, so the closest variant is:
 *   weights UINT2, activations 1-bit, groups of g=4 (or 8) weights,
 *   LUT[row][group][activation_pattern] -> partial dot.
 * Runtime per row = H/g lookups + adds. Compare with 2-bit W2A1 popcount (0.63 ns/row).
 *
 * Build: cc -O3 -march=native -o tmp/tmac_lut shared/bitops/tmac_lut_probe.c
 * Run:   taskset -c 23 tmp/tmac_lut check && taskset -c 23 tmp/tmac_lut bench
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static volatile unsigned v_sink;
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }

static int popcnt64(uint64_t x){ return __builtin_popcountll(x); }

/* weights: rows x H, 2-bit values; acts: H bits */
static void build_lut(uint8_t *lut, const uint8_t *w2, int rows, int H, int g){
    int groups=H/g, pats=1<<g;
    for (int r=0;r<rows;r++){
        for (int gr=0;gr<groups;gr++){
            for (int pat=0;pat<pats;pat++){
                int s=0;
                for (int j=0;j<g;j++) if (pat>>j&1) s += w2[(size_t)r*H+gr*g+j];
                lut[((size_t)r*groups+gr)*pats+pat]=(uint8_t)s;
            }
        }
    }
}

static long lut_dot(const uint8_t *lut, uint64_t A, int groups, int g){
    long s=0; int pats=1<<g;
    for (int gr=0;gr<groups;gr++){
        int pat=(int)((A>>(gr*g)) & (pats-1));
        s += lut[(size_t)gr*pats+pat];
    }
    return s;
}

static void bench(int H,int rows,int reps){
    int g=4;
    int groups=H/g;
    uint8_t *w2=malloc((size_t)rows*H);
    uint8_t *lut=malloc((size_t)rows*groups*(1<<g));
    uint64_t s=0x9E3779B97F4A7C15ull;
    for (size_t i=0;i<(size_t)rows*H;i++){ s^=s<<13; s^=s>>7; s^=s<<17; w2[i]=(uint8_t)(s%4); }
    build_lut(lut,w2,rows,H,g);
    uint64_t A=0x9E3779B97F4A7C15ull;
    double t0=now(); long nrows=0;
    for (int rep=0;rep<reps;rep++){
        for (int r=0;r<rows;r++){
            v_sink += (unsigned)lut_dot(lut + (size_t)r*groups*(1<<g), A, groups, g);
        }
        nrows += rows;
    }
    double t=now()-t0;
    printf("LUT g=%d H=%d rows=%d  %.3f ns/row  -> H64/L6(4864 rows) %.3f us/byte\n",
           g,H,rows,t/(double)nrows*1e9, 4864*(t/(double)nrows*1e9)/1000.0);
    free(w2); free(lut);
}

int main(int argc,char**argv){
    if (argc>1 && !strcmp(argv[1],"check")){
        int H=64, rows=8, g=4, groups=H/g;
        uint8_t w2[8*64]; uint64_t A=0x9E3779B97F4A7C15ull;
        for (int i=0;i<rows*H;i++) w2[i]=(uint8_t)((i*7+3)%4);
        uint8_t lut[8*16*16]; build_lut(lut,w2,rows,H,g);
        for (int r=0;r<rows;r++){
            int s=0; for (int j=0;j<H;j++) if (A>>j&1) s+=w2[r*H+j];
            int l=(int)lut_dot(lut+(size_t)r*groups*16,A,groups,g);
            if (s!=l){ printf("CHECK FAIL r=%d %d %d\n",r,s,l); return 1; }
        }
        printf("CHECK ok: LUT == scalar UINT2 dot over activation bits\n");
        return 0;
    }
    /* measure; reps chosen so rows*reps ~ 2e7 */
    bench(64,4864,4000);
    return 0;
}
