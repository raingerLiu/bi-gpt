#include "policy.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a13;

int main(int argc,char** argv){
    if(argc!=7) return 2;
    const auto m=Model13::load(argv[1],argv[2],argv[3]);
    State state;
    Plan plan;
    for(Byte x:bytes(argv[4])){
        auto h=state.mem.read();
        prepare(m,state,h,plan,SPAN);
        plan.accept(x,Byte(proposed(state,plan)));
        state.push(m.w,h,x);
    }
    U n=std::stoul(argv[5]),rng=0xD459A721,forced=0,remain=n;
    Utf8 syntax;
    std::vector<Byte> output(n);
    auto start=ns(CLOCK_MONOTONIC);
    for(auto& x:output){
        U syntax_id=syntax.state(remain--),p=1;
        auto hint=state.mem.read();
        Readout r(hint);
        prepare(m,state,hint,plan,SPAN);
        U pick=proposed(state,plan);
        for(U k=0;k<8;k++){
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            U q=m.tree.prob(state.mem.h,p);
            U b=nudge(pick,p,k,r.predict(m.gate,p,k,q))>(rng>>16);
            if(!(syntax.choices[syntax_id][p]&(1u<<b))) {b^=1; ++forced;}
            r.accept(b,q);
            p=(p<<1)|b;
        }
        x=Byte(p);
        syntax.accept(x);
        plan.accept(x,Byte(pick));
        state.push(m.w,hint,x);
    }
    Big elapsed=ns(CLOCK_MONOTONIC)-start;
    std::ofstream out(argv[6],std::ios::binary);
    out.write((char*)output.data(),n);
    out.close();
    if(!out || syntax.pending) return 3;
    std::cout<<elapsed<<' '<<forced<<'\n';
}
