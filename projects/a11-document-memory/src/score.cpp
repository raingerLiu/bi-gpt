#include "memory.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a11;
constexpr U arms=8;
struct Part {U count=0;double bits[arms]{};};
struct Band {U count=0,hits=0;double gain=0,hit_gain=0;};
static double loss[scale];
int main(int argc,char** argv){
    if(argc!=6) return 2;
    std::string base=argv[1];
    auto local=Model::load(base+".w.512"),single=Model::load(base+".w.644"),full=Model::load(base+".full.644");
    auto gate=Gate::load(argv[2]);
    U fixed=std::stoul(argv[3]);
    if(fixed>15) return 3;
    std::vector<Big> seen;
    seen.reserve(9*M);
    docs(bytes(argv[4]),[&](const Byte* p,U n){
        Big h=0;
        for(U i=0;i<n;i++){
            if(i>=7) seen.push_back(h&mask);
            h=(h<<8)|p[i];
        }
    });
    std::sort(seen.begin(),seen.end());
    seen.erase(std::unique(seen.begin(),seen.end()),seen.end());
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    U rng=0xFE2B7193;
    docs(bytes(argv[5]),[&](const Byte* p,U n){
        Memory mem;
        Part parts[3]{};
        Band bands[6]{};
        for(U i=0;i<n;i++){
            U label=i<7?2:std::binary_search(seen.begin(),seen.end(),mem.h&mask);
            auto& a=parts[label];
            ++a.count;
            auto best=mem.read(),corr=best;
            if(best.distance>32){
                rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
                corr.value=mem.previous(33+rng%(std::min(i,horizon)-32));
            }
            Readout r(best),near(mem.read(32)),mid(mem.read(512)),scrambled(corr);
            U prefix=1;
            double gain=0;
            for(U k=0;k<8;k++){
                U y=(p[i]>>(7-k))&1,q=local.prob(mem.h,prefix);
                U prior=r.applies(prefix,k)?adjust(q,r.bit(k),fixed):q;
                U pred[arms]={q,single.prob(mem.h,prefix),full.prob(mem.h,prefix),prior,
                        near.predict(gate,prefix,k,q),mid.predict(gate,prefix,k,q),
                        scrambled.predict(gate,prefix,k,q),r.predict(gate,prefix,k,q)};
                auto cost=[&](U v){return loss[y?v:scale-v];};
                for(U j=0;j<arms;j++) a.bits[j]+=cost(pred[j]);
                gain+=cost(q)-cost(pred[7]);
                r.accept(y,q);
                near.surprise=mid.surprise=scrambled.surprise=r.surprise;
                prefix=(prefix<<1)|y;
            }
            auto& b=bands[best.length?1+best.age():0];
            ++b.count;
            b.gain+=gain;
            if(best.length && best.value==p[i]){++b.hits;b.hit_gain+=gain;}
            mem.push(p[i]);
        }
        for(auto& a:parts){
            std::cout<<a.count<<' ';
            for(auto x:a.bits) std::cout<<x<<' ';
        }
        for(auto& b:bands) std::cout<<b.count<<' '<<b.hits<<' '<<b.gain<<' '<<b.hit_gain<<' ';
        std::cout<<'\n';
    });
}
