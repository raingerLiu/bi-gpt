#include "link.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace link28;
struct Bin {
    int64_t error=0;
    Big uncertainty=0,key=0;
    U count=0,len=0;
    void push(U q,U y){
        error+=(int(y)<<16)-int(q);
        uncertainty+=(q*(scale-q)+32768)>>16;
        ++count;
    }
    Big pack()const{
        if(!count)return 0;
        Big den=uncertainty+4*scale;
        int w=int(std::min<Big>(96,(Big(std::abs(error))*46+den/2)/den));
        U code=96+(error<0?-w:w);
        U band=(count>=2)+(count>=4)+(count>=16)+(count>=64);
        U g=5*len+band;
        return tag(key)|(Big(1)<<42)|(Big(g)<<48)|(Big(code)<<56);
    }
};
template<class F>
static void loop(const std::string& name,const std::string& probabilities,bool top,F handle){
    auto buf=bytes(name);
    std::ifstream inp(probabilities,std::ios::binary);
    docs(buf,[&](const Byte* data,U n){
        std::vector<Q> log(n*8);
        if(!inp.read((char*)log.data(),n*16))throw std::runtime_error("q16");
        MultiMemory m;
        for(U i=0;i<n;i++){
            Cues c(m);
            if(c.cap && (data[i]>>6)==1){
                U p=(256+data[i])>>5;
                for(U k=3;k<8;k++){
                    U y=(data[i]>>(7-k))&1;
                    if(!c.active(p,k))throw std::runtime_error("active");
                    handle(c.key(top,p,k),c.len,log[8*i+k],y);
                    p=(p<<1)|y;
                }
            }
            m.push(data[i]);
        }
    });
    if(inp.peek()!=EOF)throw std::runtime_error("trailing");
}
static void rewire(Model28& net){
    U rng=28003;
    std::vector<U> groups[classes];
    for(U i=0;i<capacity;i++)if(net.slots[i]){
        auto& v=groups[Model28::group(net.slots[i])];
        v.push_back(i);
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
        Big& other=net.slots[v[rng%v.size()]];
        Big bits=(other^net.slots[i])&(Big(255)<<56);
        other^=bits;net.slots[i]^=bits;
    }
}
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Big t=ns();
    bool top=std::string(argv[1])=="cap";
    Model28 net;
    Odds odds;
    Big events=0,miss=0,active=0;
    U used=0;
    {
        std::vector<Bin> bins(capacity);
        loop(argv[2],argv[3],top,[&](Big key,U len,U q,U y){
            ++events;
            for(U i=slot(key);i<slot(key)+2;i++){
                auto& b=bins[i];
                if(b.count && b.key!=key)continue;
                if(!b.count){b.key=key;b.len=len;++used;}
                b.push(q,y);return;
            }
            ++miss;
        });
        for(U i=0;i<capacity;i++)net.slots[i]=bins[i].pack();
    }
    Big fit=ns();
    Big losses[classes][6]{};
    std::vector<U> cost(scale);
    for(U j=1;j<scale;j++)cost[j]=log_cost(j);
    loop(argv[4],argv[5],top,[&](Big key,U,U q,U y){
        Big v=net.find(key);
        if(!v)return;
        ++active;
        for(U gain=0;gain<=5;gain++){
            U r=odds.apply(q,clamp(scaled(Model28::value(v),gain)));
            losses[Model28::group(v)][gain]+=cost[y?r:scale-r];
        }
    });
    for(U j=0;j<classes;j++){
        auto a=losses[j];
        U i=std::min_element(a,a+6)-a;
        if(a[i]+8*a06::tree_detail::unit<a[0])net.gain[j]=Byte(i);
    }
    net.save(argv[6]);
    Big finish=ns();
    if(top){rewire(net);net.save(std::string(argv[6])+".wrong");}
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r))return 3;
    std::cout<<events<<' '<<miss<<' '<<used<<' '<<active<<' '<<fit-t<<' '<<finish-fit<<' '<<ns()-finish<<' '<<r.ru_maxrss;
    for(auto v:net.gain)std::cout<<' '<<U(v);
    std::cout<<'\n';
}
