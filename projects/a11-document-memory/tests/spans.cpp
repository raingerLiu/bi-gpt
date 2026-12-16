// Post-hoc attribution by retrieved length before observing the label.
#include "memory.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a11;
struct Part {
    U count=0,hit=0;
    double local=0,read=0;
};
static double loss[scale];

int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto m=Model::load(argv[1]),local=Model::load(argv[2]);
    auto g=Gate::load(argv[3]);
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    docs(bytes(argv[4]),[&](const Byte* p,U n){
        Memory mem;
        Part bins[5]{};
        for(U i=0;i<n;i++){
            auto hint=mem.read();
            U len=hint.length;
            auto& bin=bins[len<3?0:len<7?1:len<12?2:len<24?3:4];
            ++bin.count;
            bin.hit+=len && hint.value==p[i];
            Readout r(hint);
            U prefix=1;
            for(U k=0;k<8;k++){
                U y=(p[i]>>(7-k))&1;
                U q=m.prob(mem.h,prefix),z=r.predict(g,prefix,k,q);
                U a=local.prob(mem.h,prefix);
                bin.local+=loss[y?a:scale-a];
                bin.read+=loss[y?z:scale-z];
                r.accept(y,q);
                prefix=(prefix<<1)|y;
            }
            mem.push(p[i]);
        }
        for(auto b:bins) std::cout<<b.count<<' '<<b.hit<<' '<<b.local<<' '<<b.read<<' ';
        std::cout<<'\n';
    });
}
