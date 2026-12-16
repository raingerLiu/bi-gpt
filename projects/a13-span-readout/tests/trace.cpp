// Inspection only: return reachable source offsets at successive filters.
// No target values, lengths or addresses are inputs to this diagnostic.
#include "policy.hpp"
#include <iostream>
using namespace a13;
int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto m=Model13::load(argv[1],argv[2],argv[3]);
    std::ifstream f(argv[4],std::ios::binary);
    if(!f) return 3;
    while(f.peek()!=EOF){
        U size;
        if(!f.read((char*)&size,4) || !size || size>65536) return 4;
        State s;
        for(U i=0;i<size;i++){
            int x=f.get();
            if(x==EOF) return 5;
            s.push(m.w,s.mem.read(),Byte(x));
        }
        U count=0;
        Anchor pool[32]{};
        auto chosen=s.anchor(pool,&count);
        auto h=s.mem.read();
        std::cout<<chosen.gap<<' '<<h.length;
        for(U i=0;i<count;i++){
            auto a=pool[i];
            U bits=0;
            for(U j=1;j<=a.limit();j++) if(s.propose(m.w,a,j).right) bits|=1u<<j;
            std::cout<<' '<<a.gap<<' '<<a.start()<<' '<<a.limit()<<' '<<U(a.fork.len)<<' '
                     <<U(a.fork.salience)<<' '<<bits;
        }
        std::cout<<'\n';
    }
}
