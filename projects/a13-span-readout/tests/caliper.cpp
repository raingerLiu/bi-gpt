#include "span.hpp"
#include <iostream>
#include <cmath>
using namespace a13;
struct Stats {U n=0,hits=0;double delta[4]{};};
int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto model=Model13::load(argv[1],argv[2],argv[3]);
    Stats stats[6][3]{};
    U total=0,tries=0;
    Big start=ns();
    docs(bytes(argv[4]),[&](const Byte* p,U n){
        if(n>20000 || total>300000) return;
        State s;
        for(U i=0;i<n;i++){
            auto h=s.mem.read();
            auto d=decide(model,s,h);
            auto& c=d.best();
            ++total;
            tries+=d.count;
            if(d.count){
                U g=(c.gain>=64)+(c.gain>=128)+(c.gain>=256)+(c.gain>=512)+(c.gain>=1024);
                U band=(d.salience>=36)+(d.salience>=44);
                auto& x=stats[g][band];
                ++x.n;
                Byte v=s.mem.previous(c.distance);
                x.hits+=v==p[i];
                Readout r(h);
                U prefix=1;
                for(U k=0;k<8;k++){
                    if((256u+v)>>(8-k)!=prefix) break;
                    U y=(p[i]>>(7-k))&1,q=model.tree.prob(s.mem.h,prefix);
                    U b=r.predict(model.gate,prefix,k,q);
                    for(U j=0;j<4;j++){
                        U a=adjust(b,(v>>(7-k))&1,7+2*j);
                        x.delta[j]+=std::log2(double(y?a:scale-a)/(y?b:scale-b));
                    }
                    r.accept(y,q);
                    prefix=(prefix<<1)|y;
                }
            }
            s.push(model.w,h,p[i]);
        }
    });
    std::cout<<total<<' '<<tries<<' '<<ns()-start<<'\n';
    for(U g=0;g<6;g++) for(U j=0;j<3;j++){
        auto& x=stats[g][j];
        std::cout<<g<<' '<<j<<' '<<x.n<<' '<<x.hits;
        for(auto a:x.delta) std::cout<<' '<<a;
        std::cout<<'\n';
    }
}
