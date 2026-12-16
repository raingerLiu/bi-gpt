#include "pack.hpp"
#include <iostream>
using namespace a18;
static Odds odds;
static Pack packed;
static Net nearNet,farNet;
int main(int argc,char** argv){
    if(argc!=9)return 2;
    Base base(argv+1);
    nearNet.load(argv[4]);farNet.load(argv[5]);packed.load(argv[6]);
    auto buf=bytes(argv[7]);
    std::ofstream out(argv[8],std::ios::binary);
    for(U offset=0;offset<buf.size();){
        if(buf.size()-offset<2)return 3;
        U n=buf[offset++],length=buf[offset++];
        if(!n || !length || offset+n+length>buf.size())return 4;
        Memory m;
        for(U i=0;i<n;i++)m.push(buf[offset++]);
        for(U i=0;i<length;i++){
            U x=buf[offset++];
            Step step(base,m);
            Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
            for(U k=0;k<8;k++){
                U p=step.p,v=step.prob(),y=(x>>(7-k))&1;
                int dz[]={0,nearNet.delta(near,p),farNet.delta(far,p),
                          clamp(packed.part(near,p,false)+packed.part(far,p,true))};
                for(int z:dz){
                    U q=odds.apply(v,m.pos<8||step.skip?0:z);
                    Q a=Q(y?q:scale-q);
                    out.write((const char*)&a,sizeof(a));
                }
                step.accept(y);
            }
            m.push(x);
        }
    }
    out.close();
    return out?0:5;
}
