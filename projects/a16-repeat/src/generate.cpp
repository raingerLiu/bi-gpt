#include "repeat.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a16;

int main(int argc,char** argv){
    if(argc!=9) return 2;
    auto m=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    Table table;
    table.load(argv[6]);
    Memory mem;
    for(Byte x:bytes(argv[3])) mem.push(x);
    U n=std::stoul(argv[4]),rng=std::stoul(argv[7]),forced=0,remain=n;
    bool use=std::stoul(argv[8]);
    Utf8 syntax;
    std::vector<Byte> output(n);
    auto start=ns(CLOCK_MONOTONIC);
    for(auto& x:output){
        U state=syntax.state(remain--),p=1;
        bool skip=use && repeated(mem);
        auto hint=skip?Hint{}:mem.read();
        Readout r(hint);
        auto proposal=skip?Proposal{}:table.lookup(mem,hint,11);
        for(U k=0;k<8;k++){
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            U q=m.prob(mem.h,p);
            U base=r.predict(gate,p,k,q);
            U b=table.predict(proposal,p,k,base,r.surprise)>(rng>>16);
            if(!(syntax.choices[state][p]&(1u<<b))) {b^=1; ++forced;}
            r.accept(b,q);
            p=(p<<1)|b;
        }
        x=Byte(p);
        syntax.accept(x);
        mem.push(x);
    }
    Big elapsed=ns(CLOCK_MONOTONIC)-start;
    std::ofstream out(argv[5],std::ios::binary);
    out.write((char*)output.data(),n);
    out.close();
    if(!out || syntax.pending) return 3;
    std::cout<<elapsed<<' '<<forced<<'\n';
}
