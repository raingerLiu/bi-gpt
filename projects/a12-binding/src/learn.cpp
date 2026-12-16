#include "bridge.hpp"
#include "tree.hpp"
#include <sys/resource.h>
#include <iostream>
using namespace a12;
using a06::tree_detail::unit;
struct Bin {
    int64_t credit[16]{};
    U n=0;
    void add(const Bin& b){
        for(U a=0;a<16;a++) credit[a]+=b.credit[a];
        n+=b.n;
    }
    U best(U parent=16) const {
        U a=std::max_element(credit,credit+16)-credit;
        if(parent<16 && credit[a]<=credit[parent]+8*unit) return parent;
        return a;
    }
};

int main(int argc,char** argv) {
    if(argc!=5) return 2;
    Big start=ns();
    auto tree=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    auto raw=bytes(argv[3]);
    auto loaded=ns();
    Weights w;
    U counts[256]{},targets[2]{},usable[2]{};
    docs(raw,[&](const Byte* p,U n){for(U i=0;i<n;i++) ++counts[p[i]];});
    for(U i=0;i<256;i++) {
        U freq=counts[i];
        // Compare to frequency thresholds relative to 1 MiB of bytes.
        for(U threshold=65536;threshold>256;threshold>>=1) w.rarity[i]+=freq<threshold;
    }
    std::vector<U> loss(scale);
    for(U q=1;q<scale;q++) loss[q]=a06::tree_detail::log_cost(q);
    std::vector<Bin> position(512),actions(2048);
    for(U stage=0;stage<=1;stage++){
        U docid=0;
        docs(raw,[&](const Byte* p,U n){
            if((docid++&1)!=stage) return;
            targets[stage]+=n;
            State state;
            for(U i=0;i<n;i++){
                auto prior=state.mem.read();
                Anchor anchor=state.anchor();
                if(anchor.gap){
                    ++usable[stage];
                    U probs[8],costs[8];
                    Readout original(prior);
                    U prefix=1;
                    for(U k=0;k<8;k++){
                        U y=(p[i]>>(7-k))&1;
                        U q=tree.prob(state.mem.h,prefix);
                        probs[k]=original.predict(gate,prefix,k,q);
                        costs[k]=original.surprise;
                        original.accept(y,q);
                        prefix=(prefix<<1)|y;
                    }
                    auto observe=[&](Proposal c){
                        if(!stage) ++position[c.index].n;
                        U prefix=1;
                        for(U k=0;k<8 && c.agrees(prefix,k);k++){
                            U y=(p[i]>>(7-k))&1,q=probs[k];
                            auto& cell=stage?actions[c.address(k,costs[k])]:position[c.index];
                            auto cost=[&](U v)->int64_t{return loss[y?v:scale-v];};
                            int64_t old=cost(q);
                            for(U a=1;a<16;a++) cell.credit[a]+=old-cost(adjust(q,c.bit(k),a));
                            prefix=(prefix<<1)|y;
                        }
                    };
                    if(!stage) for(U j=1;j<=anchor.limit();j++) observe(state.propose(w,anchor,j));
                    else observe(state.choose(w,anchor));
                }
                state.push(w,prior,p[i]);
            }
        });
        if(!stage){
            for(U j=0;j<position.size();j++){
                auto& b=position[j];
                // Q12 expected gain per proposal, penalized by 8 bits and
                // shrunk toward zero with 128 equivalent neutral examples.
                int64_t net=b.credit[b.best()]-8*unit;
                if(net>0) w.scores[j]=Q(std::min<int64_t>(65535,(net/(b.n+128))>>6));
            }
        }
    }
    if(targets[0]+targets[1]!=M) return 3;
    U sizes[]={1,8,16,32,64,512,2048};
    std::vector<Byte> prev(1,0);
    for(U limit:sizes) {
        std::vector<Bin> groups(limit);
        for(U j=0;j<actions.size();j++) groups[j/(2048/limit)].add(actions[j]);
        std::vector<Byte> next(limit);
        for(U j=0;j<limit;j++) next[j]=groups[j].best(prev[j/(limit/prev.size())]);
        prev.swap(next);
    }
    std::copy(prev.begin(),prev.end(),w.strength.begin());
    auto fitted=ns();
    w.save(argv[4]);
    auto done=ns();
    rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)) return 4;
    std::cout<<loaded-start<<' '<<fitted-loaded<<' '<<done-fitted<<' '<<usage.ru_maxrss<<' '
             <<targets[0]<<' '<<targets[1]<<' '<<usable[0]<<' '<<usable[1]<<' '
             <<sizeof(State)<<' '<<sizeof(Weights)<<' '<<sizeof(Anchor)+sizeof(Proposal)+sizeof(Readout)+sizeof(Hint)<<'\n';
}
