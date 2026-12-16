#include "pack.hpp"
#include <iomanip>
#include <iostream>
#include <cstring>
#include <cmath>
using namespace a18;
struct Pair {U i,p,j,q;Byte x,y,clean,common;};
static_assert(sizeof(Pair)==20);
static Odds odds;
static Pack pack;
static Net farNet,nearNet;
static double loss[scale];
static void permute(const Memory& m,Memory& tmp,U& rng){
    tmp.pos=std::min(64u,m.pos);
    for(U i=1;i<=tmp.pos;i++)tmp.ring[tmp.pos-i]=m.previous(i);
    for(U n=tmp.pos;n>12;n--){
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
        std::swap(tmp.ring[n-12],tmp.ring[rng%(n-11)]);
    }
}
static int full(const Net& net,const Features& f,U p){
    int x=0;
    for(U b=0;b<banks;b++) if(f.active[b])x+=scaled(net.w[f.addr(b,p)],net.gain[b]);
    return x;
}
static U greedy(const Base& b,const Memory& m,const Features& near,const Features& far,bool use){
    Step s(b,m);
    while(s.k<8){
        U q=s.prob();
        int d=pack.part(near,s.p,false)+(use?pack.part(far,s.p,true):0);
        s.accept(odds.apply(q,s.skip?0:clamp(d))>=32768);
    }
    return s.p-256;
}
int main(int argc,char** argv){
    if(argc!=11)return 2;
    Base b(argv+1);
    farNet.load(argv[4]);nearNet.load(argv[5]);pack.load(argv[6]);
    auto data=bytes(argv[7]),buf=bytes(argv[8]);
    for(U i=1;i<scale;i++)loss[i]=16-std::log2(double(i));
    std::ofstream txt(argv[9]),out(argv[10],std::ios::binary);
    std::vector<const Byte*> starts;
    std::vector<U> lengths;
    txt<<std::setprecision(17);
    Memory tmp;
    U rng=170001;
    docs(data,[&](const Byte* p,U n){
        starts.push_back(p);lengths.push_back(n);
        Memory m;
        double scores[6]{};
        for(U i=0;i<n;i++){
            Step s(b,m);
            Features f(m,Cue::read(m,true)),a(m,Cue::read(m,false));
            permute(m,tmp,rng);
            Features mix(m,Cue::read(tmp,true));
            for(U k=0;k<8;k++){
                U q=s.prob(),y=(p[i]>>(7-k))&1;
                int x=pack.part(a,s.p,false),z=pack.part(f,s.p,true);
                int deltas[]={0,nearNet.delta(a,s.p),x,x+z,x+pack.part(mix,s.p,true),
                              full(nearNet,a,s.p)+full(farNet,f,s.p)};
                for(U j=0;j<6;j++){
                    U v=odds.apply(q,i<8 || s.skip?0:clamp(deltas[j]));
                    scores[j]+=loss[y?v:scale-v];
                }
                s.accept(y);
            }
            m.push(p[i]);
        }
        txt<<n;
        for(double v:scores)txt<<' '<<v;
        txt<<'\n';
    });
    rng=180001;
    if(buf.size()%20)return 3;
    for(U offset=0;offset<buf.size();offset+=20){
        Pair z;
        std::memcpy(&z,buf.data()+offset,20);
        if(!z.clean)continue;
        if(z.i>=z.j || z.j>=starts.size() || z.p<64 || z.q<64 || z.p>=lengths[z.i] || z.q>=lengths[z.j])return 4;
        Memory m[2];
        for(U l=0;l<2;l++){
            auto p=starts[l?z.j:z.i]+(l?z.q:z.p)-64;
            for(U j=0;j<64;j++)m[l].push(p[j]);
        }
        for(U l=0;l<2;l++){
            const Memory& a=m[l];
            if(a.read().length)return 5;
            permute(a,tmp,rng);
            Features near(a,Cue::read(a,false));
            Features f[]={Features(a,Cue::read(a,true)),Features(a,Cue::read(m[1-l],true)),
                          Features(a,Cue::read(tmp,true)),Features(a,{})};
            for(U j=0;j<4;j++)out.put(char(greedy(b,a,near,f[j],j!=3)));
            Step s(b,a);
            double scores[4]{};
            for(U k=0;k<8;k++){
                U q=s.prob(),y=((l?z.y:z.x)>>(7-k))&1;
                int x=pack.part(near,s.p,false);
                for(U j=0;j<4;j++){
                    int delta=x+pack.part(f[j],s.p,true);
                    U v=odds.apply(q,s.skip?0:clamp(delta));
                    scores[j]+=loss[y?v:scale-v];
                }
                s.accept(y);
            }
            out.write((const char*)scores,sizeof(scores));
        }
    }
    txt.close();out.close();
    return txt && out?0:6;
}
