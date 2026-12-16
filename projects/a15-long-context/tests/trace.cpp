#include "long.hpp"
#include <iostream>
using namespace a15;

int main(int argc,char** argv){
    if(argc!=5) return 2;
    std::string base=argv[1];
    auto model=Model::load(base+".tree");
    auto gate=Gate::load(base+".gate");
    Table table;
    table.load(argv[2]);
    auto stream=bytes(argv[3]);
    U n=std::stoul(argv[4]);
    Memory mem;
    for(Byte x:stream) mem.push(x);
    for(U i=0;i<n;i++){
        auto h=mem.read();
        auto a=table.lookup(mem,h,11);
        U x=mem.previous(1);
        std::cout<<i<<' '<<x<<' '<<h.length<<' '<<h.distance<<' '<<h.value<<' '<<a.word;
        for(U mode=0;mode<4;mode++){
            Readout r(h);
            U p=1;
            for(U k=0;k<8;k++){
                U q=model.prob(mem.h,p);
                U b=(x>>(7-k))&1;
                U v=(mode&1)?r.predict(gate,p,k,q):q;
                if(mode&2) v=table.predict(a,p,k,v,r.surprise);
                std::cout<<' '<<(b?v:scale-v);
                r.accept(b,q);
                p=(p<<1)|b;
            }
        }
        std::cout<<'\n';
        mem.push(x);
    }
}
