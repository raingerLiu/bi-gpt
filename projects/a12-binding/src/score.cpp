#include "bridge.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a12;
constexpr U arms=7;
struct Part {U count=0; double bits[arms]{};};
struct Uses { U n=0,changed=0,same=0,hit=0; double gain=0; };
static double loss[scale];

static U draw(U& x,U n) {
    x^=x<<13;x^=x>>17;x^=x<<5;
    return x%n;
}
int main(int argc,char** argv){
    if(argc!=7) return 2;
    auto local=Model::load(argv[1]),full=Model::load(argv[2]);
    auto gate=Gate::load(argv[3]);
    auto w=Weights::load(argv[4]);
    std::vector<Big> seen;
    seen.reserve(9*M);
    docs(bytes(argv[5]),[&](const Byte* p,U n){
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
    U rng=0x1200183B;
    docs(bytes(argv[6]),[&](const Byte* p,U n){
        State state;
        Part parts[3]{};
        Uses bins[5]{};
        for(U i=0;i<n;i++){
            Big h=state.mem.h;
            U label=i<7?2:std::binary_search(seen.begin(),seen.end(),h&mask);
            auto& part=parts[label];
            ++part.count;
            auto prior=state.mem.read();
            Readout r(prior);
            Anchor pool[32]{};
            U count=0;
            auto a=state.anchor(pool,&count);
            auto c=state.choose(w,a),other=c,jump=c,moved=c;
            if(count){
                auto b=pool[draw(rng,count)];
                other=state.propose(w,b,1+draw(rng,b.limit()));
                jump=state.propose(w,a,1+draw(rng,a.limit()));
                moved.value=state.mem.previous(33+draw(rng,std::min(i,horizon)-32));
            }
            auto& bin=bins[!c.offset?0:c.right<2?1+c.right:c.right<4?3:4];
            ++bin.n;
            bin.hit+=c.offset && c.value==p[i];
            bin.same+=c.offset && c.offset==a.gap;
            bool changed=false;
            U prefix=1;
            for(U k=0;k<8;k++){
                U y=(p[i]>>(7-k))&1,q=local.prob(h,prefix);
                U base=r.predict(gate,prefix,k,q);
                auto read=[&](Proposal v){return v.predict(w,prefix,k,base,r.surprise);};
                U b=read(c);
                U pred[arms]={full.prob(h,prefix),base,read(other),read(jump),read(moved),b,
                               c.agrees(prefix,k)?adjust(base,c.bit(k),15):base};
                auto cost=[&](U v){return loss[y?v:scale-v];};
                for(U j=0;j<arms;j++) part.bits[j]+=cost(pred[j]);
                bin.gain+=cost(base)-cost(b);
                changed|=base!=b;
                r.accept(y,q);
                prefix=(prefix<<1)|y;
            }
            bin.changed+=changed;
            state.push(w,prior,p[i]);
        }
        for(auto& a:parts){
            std::cout<<a.count<<' ';
            for(auto x:a.bits) std::cout<<x<<' ';
        }
        for(auto& b:bins) std::cout<<b.n<<' '<<b.changed<<' '<<b.same<<' '<<b.hit<<' '<<b.gain<<' ';
        std::cout<<'\n';
    });
}
