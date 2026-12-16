#include "pack.hpp"
#include <iostream>
using namespace a18;
int main(int argc,char** argv){
    if(argc!=7)return 2;
    auto t=ns();
    Base b(argv+1);
    Pack net;
    net.load(argv[4]);
    Odds odds;
    std::ofstream out(argv[6],std::ios::binary);
    Big count=0;
    docs(bytes(argv[5]),[&](const Byte* p,U n){
        MultiMemory m;
        std::vector<Q> row;
        row.reserve(n*8);
        for(U i=0;i<n;i++){
            Step z(b,m);
            Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
            for(U k=0;k<8;k++){
                U q=z.prob();
                int v=z.skip||i<8?0:clamp(net.part(near,z.p,false)+net.part(far,z.p,true));
                row.push_back(Q(odds.apply(q,v)));
                z.accept((p[i]>>(7-k))&1);
            }
            m.push(p[i]);
        }
        count+=n;
        out.write((const char*)row.data(),row.size()*2);
    });
    out.close();
    if(!out)return 3;
    std::cout<<count<<' '<<ns()-t<<'\n';
}
