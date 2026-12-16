#include "memory.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
using namespace a11;

static double loss[scale];
struct Bin {
    U count=0,hits=0;
    double on=0,off=0,single=0;
};

int main(int argc,char** argv){
    if(argc<4) return 2;
    auto data=bytes(argv[1]),labels=bytes(argv[2]);
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    for(int model=3;model<argc;model++){
        std::string prefix=argv[model];
        auto tree=Model::load(prefix+".tree"),control=Model::load(prefix+".single");
        auto gate=Gate::load(prefix+".gate");
        U offset=0;
        docs(data,[&](const Byte* p,U n){
            Memory mem;
            Bin bins[10]{};
            if(offset+n>labels.size()) throw std::runtime_error("short labels");
            for(U i=0;i<n;i++){
                U x=p[i];
                auto hint=mem.read();
                Readout r(hint);
                U group=labels[offset++];
                if(group>4 || (group==4)!=(i<7)) throw std::runtime_error("stratum");
                auto& v=bins[group*2+bool(hint.length)];
                v.count++;
                v.hits+=hint.length && hint.value==x;
                U prefix=1;
                for(U k=0;k<8;k++){
                    U y=(x>>(7-k))&1;
                    U q=tree.prob(mem.h,prefix);
                    U a=r.predict(gate,prefix,k,q);
                    U alt=control.prob(mem.h,prefix);
                    v.on+=loss[y?a:scale-a];
                    v.off+=loss[y?q:scale-q];
                    v.single+=loss[y?alt:scale-alt];
                    r.accept(y,q);
                    prefix=(prefix<<1)|y;
                }
                mem.push(x);
            }
            for(auto b:bins) std::cout<<b.count<<' '<<b.hits<<' '<<b.on<<' '<<b.off<<' '<<b.single<<' ';
            std::cout<<'\n';
        });
        if(offset!=labels.size()) return 3;
    }
}
