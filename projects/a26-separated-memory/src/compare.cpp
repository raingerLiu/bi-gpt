#include "separate.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a11;
static double loss[scale];

int main(int argc,char** argv){
    if(argc!=7)return 2;
    auto tree=Model::load(argv[1]);
    Gate single=Gate::load(argv[2]),multi=Gate::load(argv[3]);
    auto one=SplitGate::load(argv[4]),many=SplitGate::load(argv[5]);
    for(U i=1;i<scale;i++)loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    docs(bytes(argv[6]),[&](const Byte* p,U n){
        MultiMemory m;
        U counts[3]{};
        double sums[3][4]{};
        for(U i=0;i<n;i++){
            auto a=m.read();
            Readout r(a);
            MultiReadout v(a);
            Separated<false> s(a);
            Separated<true> t(a);
            U g=!a.size?0:a.conflict()?2:1;
            ++counts[g];
            U prefix=1;
            for(U k=0;k<8;k++){
                U raw=tree.prob(m.h,prefix),y=(p[i]>>(7-k))&1;
                U q[4]={r.predict(single,prefix,k,raw),v.predict(multi,prefix,k,raw),
                        s.predict(one,prefix,k,raw),t.predict(many,prefix,k,raw)};
                if(g!=2 && q[2]!=q[3])throw std::runtime_error("shared");
                for(U j=0;j<4;j++)sums[g][j]+=loss[y?q[j]:scale-q[j]];
                prefix=(prefix<<1)|y;
                r.accept(y,raw);v.accept(y,raw);s.accept(y,raw);t.accept(y,raw);
            }
            m.push(p[i]);
        }
        for(U g=0;g<3;g++){
            std::cout<<counts[g];
            for(double x:sums[g])std::cout<<' '<<x;
            if(g<2)std::cout<<' ';
        }
        std::cout<<'\n';
    });
}
