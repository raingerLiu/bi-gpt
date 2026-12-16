#include "pack.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a18;

// One deployment at a time, no extra weights loaded for the other arms.
struct Predictor {
    Base base;
    Odds odds;
    U arm;
    std::vector<Net> net;
    std::vector<Pack> packed;
    Predictor(char** argv):base(argv+1),arm(std::stoul(argv[4])){
        if(arm==3){packed.resize(1);packed[0].load(argv[5]);}
        else if(arm){net.resize(1);net[0].load(argv[5]);}
    }
    int delta(U p,const Features& near,const Features& far) const{
        if(!arm)return 0;
        if(arm==3)return clamp(packed[0].part(near,p,false)+packed[0].part(far,p,true));
        return net[0].delta(arm==1?near:far,p);
    }
    void generate(const Byte* p,U n,U size,U rng,std::ofstream& out,bool timed)const{
        Memory mem;
        for(U i=0;i<n;i++)mem.push(p[i]);
        Utf8 syntax;
        U forced=0,left=size;
        std::vector<Byte> output(size);
        Big start=ns(CLOCK_MONOTONIC);
        for(auto& x:output){
            Step step(base,mem);
            Features near(mem,arm&1?Cue::read(mem,false):Cue{});
            Features far(mem,arm&2?Cue::read(mem,true):Cue{});
            U state=syntax.state(left--);
            for(U k=0;k<8;k++){
                rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
                U q=step.prob();
                int z=step.skip || mem.pos<8?0:delta(step.p,near,far);
                U b=odds.apply(q,z)>(rng>>16);
                if(!(syntax.choices[state][step.p]&(1u<<b))){b^=1;++forced;}
                step.accept(b);
            }
            x=Byte(step.p);
            syntax.accept(x);
            mem.push(x);
        }
        auto elapsed=ns(CLOCK_MONOTONIC)-start;
        if(syntax.pending)throw std::runtime_error("utf8");
        out.write((char*)output.data(),size);
        if(timed)std::cout<<elapsed<<' '<<forced<<'\n';
    }
};

int main(int argc,char** argv){
    if(argc!=11)return 2;
    Predictor model(argv);
    auto raw=bytes(argv[6]);
    U length=std::stoul(argv[7]),state=std::stoul(argv[8]);
    std::ofstream out(argv[9],std::ios::binary);
    if(std::string(argv[10])=="batch")
        docs(raw,[&](const Byte* p,U n){model.generate(p,n,length,state,out,false);});
    else model.generate(raw.data(),raw.size(),length,state,out,true);
    out.close();
    return out?0:3;
}
