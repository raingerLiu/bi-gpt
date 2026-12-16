// The scorer never receives the original continuations.
#include "long.hpp"
#include <iostream>
using namespace a15;

static U generate(const Model& m,const Gate& g,const Table* t,U w,const Memory& hist){
    // Only one byte. Prompts contain no eligible document match.
    auto hint=hist.read();
    if(hint.length) throw std::runtime_error("eligible in-document match");
    Readout r(hint);
    auto a=t?t->lookup(hist,hint,w):Proposal{};
    U p=1;
    for(U k=0;k<8;k++){
        U q=m.prob(hist.h,p),v=r.predict(g,p,k,q);
        if(t) v=t->predict(a,p,k,v,r.surprise);
        U b=v>=32768;
        r.accept(b,q);
        p=(p<<1)|b;
    }
    return Byte(p);
}

int main(int argc,char** argv){
    if(argc!=4) return 2;
    std::string base=argv[1],path=argv[2];
    auto big=Model::load(base+".8192.tree"),small=Model::load(base+".4096.tree");
    auto gb=Gate::load(base+".8192.gate"),gs=Gate::load(base+".4096.gate");
    Table table[4];
    const std::string suffix[]={".long",".short",".long.wrong",".long.null"};
    for(U j=0;j<4;j++) table[j].load(path+suffix[j]);
    auto raw=bytes(argv[3]);
    if(raw.size()%11) return 3;
    Memory hist;
    for(U i=0;i<raw.size();i+=11){
        // All reads limited to 11 bytes. Clear just the nine touched heads.
        hist.pos=0; hist.h=0;
        U used[11]{};
        for(U k=0;k<11;k++){
            used[k]=hist.slot();
            hist.push(raw[i+k]);
        }
        auto a=table[0].lookup(hist,{},11);
        std::cout<<a.word<<' '<<generate(big,gb,nullptr,7,hist)<<' '<<generate(small,gs,nullptr,7,hist);
        for(U j=0;j<4;j++) std::cout<<' '<<generate(small,gs,table+j,j==1?7:11,hist);
        std::cout<<'\n';
        for(U k:used) hist.head[k]=0;
    }
}
