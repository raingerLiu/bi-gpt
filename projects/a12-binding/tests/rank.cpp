// External diagnostic: compare likelihoods of two supplied continuations.
// Neither the second option nor its probability affects scoring of the first.
#include "bridge.hpp"
#include <iostream>
#include <cmath>
#include <iomanip>
using namespace a12;
static double loss[scale];

int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto m=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    auto w=Weights::load(argv[3]);
    std::ifstream f(argv[4],std::ios::binary);
    if(!f) return 3;
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    while(f.peek()!=EOF){
        U size;
        if(!f.read((char*)&size,4) || !size || size>65536) return 4;
        State original;
        for(U i=0;i<size;i++){
            int x=f.get();
            if(x==EOF) return 5;
            original.push(w,original.mem.read(),Byte(x));
        }
        for(U choice=0;choice<2;choice++){
            State state=original;
            double totals[2]{},first[2]{};
            for(U i=0;i<4;i++){
                int x=f.get();
                if(x==EOF) return 6;
                auto hint=state.mem.read();
                Readout r(hint);
                auto c=state.choose(w,state.anchor());
                U prefix=1;
                for(U k=0;k<8;k++){
                    U y=(x>>(7-k))&1,q=m.prob(state.mem.h,prefix);
                    U base=r.predict(gate,prefix,k,q);
                    U bridge=c.predict(w,prefix,k,base,r.surprise);
                    totals[0]+=loss[y?base:scale-base];
                    totals[1]+=loss[y?bridge:scale-bridge];
                    r.accept(y,q);
                    prefix=(prefix<<1)|y;
                }
                if(!i){first[0]=totals[0];first[1]=totals[1];}
                state.push(w,hint,Byte(x));
            }
            std::cout<<totals[0]<<' '<<totals[1]<<' '<<first[0]<<' '<<first[1]<<' ';
        }
        std::cout<<'\n';
    }
}
