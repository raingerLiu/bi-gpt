#include "context.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a07;

int main(int argc,char** argv) {
    if(argc!=5) return 2;
    auto m=Model32::load(argv[1]);
    U n=std::stoul(argv[3]),rng=0xD459A721;
    std::ifstream prompt(argv[2],std::ios::binary);
    if(!prompt) return 3;
    State s;
    for(int x=prompt.get();x!=EOF;x=prompt.get()) s.push(x);
    Utf8 syntax;
    std::vector<Byte> output(n);
    U forced=0,remain=n;
    auto start=ns(CLOCK_MONOTONIC);
    for(auto& x:output){
        U state=syntax.state(remain--);
        auto h=m.mode==MATCH?s.match():Hint{};
        U p=1;
        for(U k=0;k<8;k++){
            auto q=m.local(s.hist,p);
            if(m.mode==LAG) h=s.fixed(m.lag[k]);
            if(m.mode!=LOCAL) q=predict(m,q,p,k,h);
            U b=q>(random_word(rng)>>16);
            if(!(syntax.choices[state][p]&(1u<<b))) {b^=1;++forced;}
            p=(p<<1)|b;
        }
        x=Byte(p);
        syntax.accept(x);
        if(m.mode==LOCAL) s.hist=next_hist(s.hist,x);
        else s.push(x);
    }
    auto elapsed=ns(CLOCK_MONOTONIC)-start;
    std::ofstream out(argv[4],std::ios::binary);
    out.write((char*)output.data(),n);
    out.close();
    if(!out || syntax.pending) return 4;
    std::cout<<elapsed<<' '<<forced<<'\n';
}
