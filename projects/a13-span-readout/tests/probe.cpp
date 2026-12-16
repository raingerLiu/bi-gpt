#include "span.hpp"
#include <iostream>
#include <cstring>
using namespace a13;

int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto model=Model13::load(argv[1],argv[2],argv[3]);
    std::ifstream f(argv[4],std::ios::binary);
    if(!f) return 3;
    while(f.peek()!=EOF){
        U size;
        if(!f.read((char*)&size,4) || !size || size>65536) return 4;
        State state;
        for(U i=0;i<size;i++){
            int x=f.get();
            if(x==EOF) return 5;
            state.push(model.w,state.mem.read(),Byte(x));
        }
        auto saved=state;
        auto h=state.mem.read();
        auto d=decide(model,state,h);
        if(std::memcmp(&saved,&state,sizeof(State))) return 6;
        std::cout<<h.length<<' '<<h.distance<<' '<<d.salience<<' '<<d.count<<' '<<d.chosen<<' '<<d.margin;
        for(U j=0;j<d.count;j++){
            auto& c=d.options[j];
            std::cout<<' '<<c.distance<<' '<<c.gain<<' '<<c.length<<' '<<c.right<<' '<<c.inner;
        }
        std::cout<<'\n';
    }
}
