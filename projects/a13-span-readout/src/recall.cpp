#include "policy.hpp"
#include <iostream>
using namespace a13;

// There are no answer options or target lengths in this stream.
int main(int argc,char** argv){
    if(argc!=5) return 2;
    const auto m=Model13::load(argv[1],argv[2],argv[3]);
    std::ifstream f(argv[4],std::ios::binary);
    if(!f) return 3;
    while(f.peek()!=EOF){
        U size=0;
        if(!f.read((char*)&size,4) || !size || size>65536) return 4;
        State state;
        Plan plans[NARMS]{};
        for(U i=0;i<size;i++){
            int x=f.get();
            if(x==EOF) return 5;
            auto hint=state.mem.read();
            auto d=decide(m,state,hint);
            for(U j=SPAN;j<NARMS;j++){
                begin(plans[j],Arm(j),d);
                plans[j].accept(x,Byte(proposed(state,plans[j])));
            }
            state.push(m.w,hint,Byte(x));
        }
        auto hint=state.mem.read();
        auto d=decide(m,state,hint);
        std::cout<<hint.distance<<' '<<hint.length<<' '<<d.count<<' '<<d.salience<<' '<<d.chosen;
        for(auto& c:d.options)
            std::cout<<' '<<c.distance<<' '<<c.length<<' '<<c.gain<<' '<<c.inner;
        for(U j=BASE;j<NARMS;j++){
            // Each arm has its own generated suffix, isolated after prefill.
            auto s=state;
            auto plan=plans[j];
            std::cout<<' '<<plan.left;
            for(U i=0;i<horizon_bytes;i++){
                auto h=s.mem.read();
                Readout r(h);
                prepare(m,s,h,plan,Arm(j));
                U pick=proposed(s,plan);
                if(!i) std::cout<<' '<<(plan.left?plan.distance:0)<<' '<<plan.left;
                auto alt=j==BRIDGE?s.choose(m.w,s.anchor()):Proposal{};
                U p=1;
                for(U k=0;k<8;k++){
                    U q=m.tree.prob(s.mem.h,p);
                    U base=r.predict(m.gate,p,k,q);
                    U prob=j==BRIDGE?alt.predict(m.w,p,k,base,r.surprise):nudge(pick,p,k,base);
                    U b=prob>=32768;
                    r.accept(b,q);
                    p=(p<<1)|b;
                }
                std::cout<<' '<<U(Byte(p));
                plan.accept(Byte(p),Byte(pick));
                s.push(m.w,h,Byte(p));
            }
        }
        std::cout<<'\n';
    }
}
