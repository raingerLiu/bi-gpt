#include "gate.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a09;

int main(int argc,char** argv){
    if(argc!=5) return 2;
    std::string prefix=argv[1];
    const Pair m=Pair::load(prefix+".n.128",prefix);
    Big h=0;
    for(Byte x:bytes(argv[2])) h=(h<<8)|x;
    U n=std::stoul(argv[3]),rng=0xD459A721,forced=0,remain=n;
    Utf8 syntax;
    std::vector<Byte> output(n);
    auto start=ns(CLOCK_MONOTONIC);
    for(auto& x:output){
        U state=syntax.state(remain--),p=1;
        Signal signal;
        for(U j=0;j<8;j++){
            U a=m.near.prob(h,p),word=m.wide.prob(h,p),w=Q(word);
            U q=mix(w,a,m.gate[signal.address(w,a,word>>16)]);
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            U b=q>(rng>>16);
            if(!(syntax.choices[state][p]&(1u<<b))) {b^=1; ++forced;}
            signal.accept(w,a,b);
            p=(p<<1)|b;
        }
        x=Byte(p);
        syntax.accept(x);
        h=(h<<8)|x;
    }
    Big elapsed=ns(CLOCK_MONOTONIC)-start;
    std::ofstream out(argv[4],std::ios::binary);
    out.write((char*)output.data(),n);
    out.close();
    if(!out || syntax.pending) return 3;
    std::cout<<elapsed<<' '<<forced<<'\n';
}
