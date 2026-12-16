#include "pack.hpp"
#include "multi.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a18;
static double loss[scale];
static Odds odds;
static Pack weights;
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Base b(argv+1);
    weights.load(argv[4]);
    std::ofstream out(argv[6],std::ios::binary);
    for(U i=1;i<scale;i++)loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    docs(bytes(argv[5]),[&](const Byte* p,U n){
        MultiMemory m;
        U counts[3]{};
        double sums[3]{};
        std::vector<Q> log;
        log.reserve(n*8);
        for(U i=0;i<n;i++){
            auto h=m.read();
            U g=!h.size?0:h.conflict()?2:1;
            ++counts[g];
            Step z(b,m);
            Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
            for(U k=0;k<8;k++){
                U y=(p[i]>>(7-k))&1,v=z.prob();
                int delta=z.skip||i<8?0:clamp(weights.part(near,z.p,false)+weights.part(far,z.p,true));
                U q=odds.apply(v,delta);
                log.push_back(Q(y?q:scale-q));
                sums[g]+=loss[log.back()];
                z.accept(y);
            }
            m.push(p[i]);
        }
        out.write((const char*)log.data(),log.size()*sizeof(Q));
        for(U g=0;g<3;g++)std::cout<<counts[g]<<' '<<sums[g]<<(g==2?'\n':' ');
    });
    out.close();
    return out?0:3;
}
