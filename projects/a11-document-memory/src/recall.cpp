#include "memory.hpp"
#include <iostream>
using namespace a11;

// Length-delimited prompts only. No ground-truth label is passed to generation.
int main(int argc,char** argv){
    if(argc!=4) return 2;
    auto m=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    std::ifstream f(argv[3],std::ios::binary);
    if(!f) return 3;
    while(f.peek()!=EOF){
        U size;
        if(!f.read((char*)&size,4) || !size || size>65536) return 4;
        Memory prompt;
        for(U i=0;i<size;i++){
            int b=f.get();
            if(b==EOF) return 5;
            prompt.push(Byte(b));
        }
        auto hint=prompt.read();
        std::cout<<hint.length<<' '<<hint.distance<<' '<<hint.value;
        for(U window:{0u,32u,512u,horizon}){
            Memory mem=prompt;
            U answer=0;
            for(U i=0;i<4;i++){
                Readout r(mem.read(window));
                U p=1;
                for(U k=0;k<8;k++){
                    U q=m.prob(mem.h,p);
                    U b=r.predict(gate,p,k,q)>=32768;
                    r.accept(b,q);
                    p=(p<<1)|b;
                }
                mem.push(Byte(p));
                answer=(answer<<8)|Byte(p);
            }
            std::cout<<' '<<answer;
        }
        std::cout<<'\n';
    }
}
