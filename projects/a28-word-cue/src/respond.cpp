#include "link.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace link28;

int main(int argc,char** argv){
    if(argc!=11)return 2;
    Base base(argv+1);
    Pack net;
    net.load(argv[4]);
    Model28 head;
    head.load(argv[5]);
    auto buf=bytes(argv[6]);
    U n=std::stoul(argv[7]),seed=std::stoul(argv[8]);
    std::ofstream out(argv[9],std::ios::binary);
    Odds odds;
    U mode=std::stoul(argv[10]);
    docs(buf,[&](const Byte* p,U size){
        MultiMemory mem;
        for(U i=0;i<size;i++)mem.push(p[i]);
        std::vector<Byte> generated(n);
        U left=n,state=seed,forced=0;
        Utf8 syntax;
        Big begin=ns(CLOCK_MONOTONIC);
        for(auto& v:generated){
            Step z(base,mem);
            Features near(mem,Cue::read(mem,false)),far(mem,Cue::read(mem,true));
            Cues c(mem);
            U r=syntax.state(left--);
            for(U k=0;k<8;k++){
                int d=z.skip||mem.pos<8?0:clamp(net.part(near,z.p,false)+net.part(far,z.p,true));
                U q=odds.apply(z.prob(),d);
                if(mode)q=head.correct(odds,q,c,mode!=2,z.p,k);
                state^=state<<13;state^=state>>17;state^=state<<5;
                U bit=q>(state>>16);
                if(!(syntax.choices[r][z.p]&(1u<<bit))){bit^=1;++forced;}
                z.accept(bit);
            }
            syntax.accept(v=Byte(z.p));
            mem.push(v);
        }
        auto elapsed=ns(CLOCK_MONOTONIC)-begin;
        if(syntax.pending)throw std::runtime_error("incomplete utf8");
        out.write((char*)generated.data(),n);
        std::cout<<elapsed<<' '<<forced<<'\n';
    });
    out.close();
    return out?0:3;
}
