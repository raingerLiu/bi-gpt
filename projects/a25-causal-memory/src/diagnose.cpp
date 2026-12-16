#include "multi.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a11;
static double loss[scale];

int main(int argc,char** argv){
    if(argc!=5)return 2;
    auto tree=Model::load(argv[1]);
    Gate single=Gate::load(argv[2]),multi=Gate::load(argv[3]);
    for(U i=1;i<scale;i++)loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    U count[7]{};
    double sums[7][4]{};
    docs(bytes(argv[4]),[&](const Byte* p,U n){
        MultiMemory m;
        for(U i=0;i<n;i++){
            auto a=m.read();
            Readout r(a);
            MultiReadout v(a);
            U prefix=1;
            for(U k=0;k<8;k++){
                U raw=tree.prob(m.h,prefix),y=(p[i]>>(7-k))&1;
                bool orig=r.applies(prefix,k),more=v.applies(prefix,k);
                // Keep the candidate definition and the learned parameters independently switchable.
                U g=!more?0:!orig?1:!a.conflict()?2:r.bit(k)!=v.bit(k)?3:
                    r.address(k,raw)!=v.address(k,raw)?4:a.consensus==2?5:6;
                U probs[]={r.predict(single,prefix,k,raw),r.predict(multi,prefix,k,raw),
                           v.predict(single,prefix,k,raw),v.predict(multi,prefix,k,raw)};
                ++count[g];
                for(U j=0;j<4;j++)sums[g][j]+=loss[y?probs[j]:scale-probs[j]];
                prefix=(prefix<<1)|y;
                r.accept(y,raw);v.accept(y,raw);
            }
            m.push(p[i]);
        }
    });
    for(U g=0;g<7;g++){
        std::cout<<count[g];
        for(double x:sums[g])std::cout<<' '<<x;
        std::cout<<'\n';
    }
}
