#include "bridge.hpp"
#include <iostream>
using namespace a12;

// Input consists solely of length-prefixed raw prompts, with no labels,
// query offsets, key boundaries or template information.
int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto m=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    auto w=Weights::load(argv[3]);
    std::ifstream f(argv[4],std::ios::binary);
    if(!f) return 3;
    while(f.peek()!=EOF){
        U size;
        if(!f.read((char*)&size,4) || !size || size>65536) return 4;
        State original;
        for(U i=0;i<size;i++){
            int x=f.get();
            if(x==EOF) return 5;
            original.push(w,original.mem.read(),Byte(x));
        }
        Anchor pool[32]{};
        U n=0;
        auto a=original.anchor(pool,&n);
        auto c=original.choose(w,a);
        auto h=original.mem.read();
        std::cout<<h.distance<<' '<<a.gap<<' '<<a.fork.dist<<' '<<U(a.fork.len)<<' '
                 <<c.offset<<' '<<c.right<<' '<<n;
        for(U j=0;j<n;j++)
            std::cout<<' '<<pool[j].gap<<' '<<pool[j].fork.dist<<' '<<U(pool[j].fork.len);
        // A span diagnostic copies four consecutive bytes at one selected
        // historical address. No subsequent lookup or probability correction.
        U span=0;
        if(c.offset) for(U j=0;j<4;j++) span=(span<<8)|original.mem.previous(a.start()-c.offset-j);
        std::cout<<' '<<span;
        for(U mode=0;mode<3;mode++){
            State state=original;
            U output=0;
            for(U step=0;step<4;step++){
                auto hint=state.mem.read();
                Readout reader(hint);
                auto choice=state.choose(w,state.anchor());
                U prefix=1;
                for(U k=0;k<8;k++){
                    U q=m.prob(state.mem.h,prefix),base=reader.predict(gate,prefix,k,q);
                    U prob=base;
                    if(mode==1) prob=choice.predict(w,prefix,k,base,reader.surprise);
                    if(mode==2 && choice.agrees(prefix,k)) prob=adjust(base,choice.bit(k),15);
                    U b=prob>=32768;
                    reader.accept(b,q);
                    prefix=(prefix<<1)|b;
                }
                output=(output<<8)|Byte(prefix);
                state.push(w,hint,Byte(prefix));
            }
            std::cout<<' '<<output;
        }
        std::cout<<'\n';
    }
}
