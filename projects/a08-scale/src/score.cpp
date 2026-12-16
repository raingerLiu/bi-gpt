#include "model.hpp"
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
using namespace a08;

// Only this external evaluator needs logarithms. No state crosses documents.
static double loss[scale];

static U stratum(const Byte* p,U i) {
    if(i<4) return 0;
    const U limit=std::min(32u,i);
    for(U d=1;d+4<=limit;d++)
        if(!std::memcmp(p+i-4,p+i-d-4,4)) return 2;
    return 1;
}

static double score(const Model& m,Big h,U x){
    double v=0;
    U prefix=1;
    for(U j=8;j;j--){
        U y=(x>>(j-1))&1;
        U q=m.prob(h,prefix);
        v+=loss[y?q:scale-q];
        prefix=(prefix<<1)|y;
    }
    return v;
}

int main(int argc,char** argv){
    if(argc!=4) return 2;
    auto m=Model::load(argv[1]);
    auto eval=bytes(argv[2]);
    bool perturb=std::stoul(argv[3]);
    if(perturb && m.window!=7) return 3;
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    docs(eval,[&](const Byte* p,U n){
        U counts[3]{};
        double bits[3][3]{};
        Big h=0;
        for(U i=0;i<n;i++){
            U group=stratum(p,i);
            ++counts[group];
            auto x=p[i];
            bits[0][group]+=score(m,h,x);
            if(perturb){
                Big recent=h&history;
                Big flipped=i>=7?(Big(__builtin_bswap32(U(h>>24)))<<24)|recent:h;
                bits[1][group]+=score(m,recent,x);
                bits[2][group]+=score(m,flipped,x);
            }
            h=((h<<8)|x)&mask;
        }
        for(auto x:counts) std::cout<<x<<' ';
        for(U j=0;j<(perturb?3u:1u);j++)
            for(auto x:bits[j]) std::cout<<x<<' ';
        std::cout<<'\n';
    });
}
