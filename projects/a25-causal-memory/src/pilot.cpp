#include "multi.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a11;
static double loss[scale];

int main(int argc,char** argv){
    if(argc!=6)return 2;
    auto tree=Model::load(argv[1]);
    Gate single=Gate::load(argv[2]),multi=Gate::load(argv[3]),reverse=Gate::load(argv[4]);
    for(U i=1;i<scale;i++)loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    auto data=bytes(argv[5]);
    docs(data,[&](const Byte* p,U n){
        MultiMemory m;
        U counts[3]{},fallback=0,changed=0;
        double sums[3][4]{};
        for(U i=0;i<n;i++){
            auto a=m.read(),b=m.read(horizon,true);
            auto original=m.Memory::read();
            if(a.distance!=original.distance || a.length!=original.length ||
               a.value!=original.value || a.consensus!=original.consensus)throw std::runtime_error("memory");
            Readout r(original);
            MultiReadout v(a),w(b);
            U g=!a.size?0:a.conflict()?2:1;
            ++counts[g];
            U prefix=1;
            for(U k=0;k<8;k++){
                U raw=tree.prob(m.h,prefix),y=(p[i]>>(7-k))&1;
                U probs[4]={raw,r.predict(single,prefix,k,raw),v.predict(multi,prefix,k,raw),w.predict(reverse,prefix,k,raw)};
                for(U j=0;j<4;j++)sums[g][j]+=loss[y?probs[j]:scale-probs[j]];
                if(!r.applies(prefix,k) && v.applies(prefix,k))++fallback;
                if(probs[1]!=probs[2])++changed;
                prefix=(prefix<<1)|y;
                r.accept(y,raw);v.accept(y,raw);w.accept(y,raw);
            }
            m.push(p[i]);
        }
        for(U g=0;g<3;g++){
            std::cout<<counts[g]<<' ';
            for(double x:sums[g])std::cout<<x<<' ';
        }
        std::cout<<fallback<<' '<<changed<<'\n';
    });
}
