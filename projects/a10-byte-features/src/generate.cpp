#include "predict.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a10;

int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto m=Extended::load(argv[1]);
    State h;
    for(Byte x:bytes(argv[2])) h.push(x,m.code);
    U n=std::stoul(argv[3]),rng=0xD459A721,forced=0,remain=n;
    Utf8 syntax;
    std::vector<Byte> output(n);
    auto start=ns(CLOCK_MONOTONIC);
    for(auto& x:output){
        U state=syntax.state(remain--),p=1;
        for(U j=0;j<8;j++){
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            U b=m.predict(h,p)>(rng>>16);
            if(!(syntax.choices[state][p]&(1u<<b))) {b^=1; ++forced;}
            p=(p<<1)|b;
        }
        x=Byte(p);
        syntax.accept(x);
        h.push(x,m.code);
    }
    Big elapsed=ns(CLOCK_MONOTONIC)-start;
    std::ofstream out(argv[4],std::ios::binary);
    out.write((char*)output.data(),n);
    out.close();
    if(!out || syntax.pending) return 3;
    std::cout<<elapsed<<' '<<forced<<'\n';
}
