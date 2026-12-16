#pragma once
#include "context.hpp"
namespace a07 {
using Scores=std::array<int64_t,16>;
struct Search {
    std::vector<U> loss;
    Scores cells[32*8]{};
    Search():loss(scale) {
        for(U q=1;q<scale;q++) loss[q]=tree_detail::log_cost(q);
    }
    void add(U idx,U q,U y,U b) {
        auto& acc=cells[idx];
        int64_t old=loss[y?q:scale-q];
        for(U s=1;s<16;s++) {
            U next=adjust(q,b,s);
            acc[s]+=old-loss[y?next:scale-next];
        }
    }
    void observe(const Model32& m,const State& state,U x) {
        auto h=state.match();
        U p=1;
        for(U k=0;k<8;k++){
            U q=m.local(state.hist,p),y=(x>>(7-k))&1;
            if(m.mode==LAG) {
                for(U d=4;d<=32;d++){
                    auto a=state.fixed(d);
                    if(a.active(p,k)) add(((d-1)<<3)+k,q,y,a.bit(k));
                }
            } else if(h.active(p,k)) add(h.offset+k,q,y,h.bit(k));
            p=(p<<1)|y;
        }
    }
    void finish(Model32& m) const {
        int64_t best[gate_count];
        std::fill_n(best,gate_count,8*tree_detail::unit);
        U stop=m.mode==LAG?256:gate_count;
        for(U i=0;i<stop;i++){
            U j=m.mode==LAG?(i&7):i;
            for(U s=1;s<16;s++) if(cells[i][s]>best[j]){
                best[j]=cells[i][s];
                m.shifts[j]=s;
                if(m.mode==LAG) m.lag[j]=(i>>3)+1;
            }
        }
    }
};
}
