#include "bridge.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a12;

int main(int argc,char** argv){
    if(argc!=7) return 2;
    auto m=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    auto w=Weights::load(argv[3]);
    State state;
    for(Byte x:bytes(argv[4])) state.push(w,state.mem.read(),x);
    U n=std::stoul(argv[5]),rng=0xD459A721,forced=0,remain=n;
    Utf8 syntax;
    std::vector<Byte> output(n);
    auto start=ns(CLOCK_MONOTONIC);
    for(auto& x:output){
        U syntax_id=syntax.state(remain--),p=1;
        auto hint=state.mem.read();
        Readout r(hint);
        auto c=state.choose(w,state.anchor());
        for(U k=0;k<8;k++){
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            U q=m.prob(state.mem.h,p);
            U base=r.predict(gate,p,k,q);
            U b=c.predict(w,p,k,base,r.surprise)>(rng>>16);
            if(!(syntax.choices[syntax_id][p]&(1u<<b))) {b^=1; ++forced;}
            r.accept(b,q);
            p=(p<<1)|b;
        }
        x=Byte(p);
        syntax.accept(x);
        state.push(w,hint,x);
    }
    Big elapsed=ns(CLOCK_MONOTONIC)-start;
    std::ofstream out(argv[6],std::ios::binary);
    out.write((char*)output.data(),n);
    out.close();
    if(!out || syntax.pending) return 3;
    std::cout<<elapsed<<' '<<forced<<'\n';
}
