#pragma once
#include "repeat.hpp"
#include "tree.hpp"

namespace a17 {
using namespace a16;
using a06::tree_detail::log_cost;
constexpr U width=1u<<21,banks=4,nweights=width*banks;
constexpr int radius=4096;

// Scores use log2 odds in 1/256 units. A zero update is exactly identity.
struct Odds {
    int16_t logit[scale]{};
    Q probability[2*radius+1]{};
    Odds(){
        for(U q=1;q<scale;q++){
            int diff=int(log_cost(scale-q))-int(log_cost(q));
            logit[q]=int16_t(diff>=0?(diff+512)/1024:-((-diff+512)/1024));
        }
        U q=1;
        for(int j=-radius;j<=radius;j++){
            // Least q achieving this logit. Center the plateau to avoid bias.
            while(q<scale-1 && logit[q]<j) ++q;
            U lo=q,hi=q;
            if(logit[q]==j){
                while(hi<scale-1 && logit[hi+1]==j) ++hi;
                probability[j+radius]=Q((lo+hi+1)/2);
                q=hi;
            } else probability[j+radius]=Q(q>1 && j-logit[q-1]<=logit[q]-j?q-1:q);
        }
    }
    U apply(U q,int delta) const {
        if(!delta)return q;
        return probability[std::clamp<int>(logit[q]+delta,-radius,radius)+radius];
    }
};
inline bool letter(U c){return (c|32)>='a' && (c|32)<='z';}
struct Cue {
    U raw=0,word=0;
    // Require both nonletter boundaries inside the selected history.
    static Cue read(const Memory& m,bool far){
        Cue c;
        U start=far?12:5;
        if(m.pos>=start+3)
            for(U i=0;i<4;i++) c.raw=(c.raw<<8)|m.previous(start+i);
        U first=far?12:1,limit=std::min(m.pos,far?64u:11u);
        for(U i=first+1;i<limit;i++){
            if(!letter(m.previous(i)) || letter(m.previous(i-1)))continue;
            U j=i,h=1;
            while(j<=limit && letter(m.previous(j))){
                h=((h<<5)+h)^(m.previous(j)|32);
                ++j;
            }
            if(j<=limit && j-i>=3){c.word=h|1;break;}
            i=j;
        }
        return c;
    }
};
inline U hash32(U x){
    x+=x<<10; x^=x>>6; x+=x<<3; x^=x>>11; x+=x<<15;
    x^=x>>16; x+=x<<7; x^=x>>13;
    return x;
}
struct Features {
    U key[banks]{};
    bool active[banks]{};
    Features(const Memory& m,Cue c){
        U h=U(m.h);
        U frag[banks]={h&0xffffff,0,h&65535,h};
        for(U b=0;b<banks;b++){
            U x=b?c.word:c.raw;
            active[b]=x!=0;
            key[b]=hash32(x)^frag[b];
        }
    }
    U addr(U b,U p) const {
        U z=key[b]^(p<<24)^(p<<9)^p;
        return (b<<21)|(hash32(z)&(width-1));
    }
};
struct Base {
    Model tree;
    Gate gate;
    Table table;
    Base(char** paths):tree(Model::load(paths[0])),gate(Gate::load(paths[1])){table.load(paths[2]);}
};
struct Step {
    const Base& base;
    const Memory& mem;
    bool skip;
    Hint hint;
    Readout r;
    Proposal a;
    U p=1,k=0,raw=0;
    Step(const Base& b,const Memory& m):base(b),mem(m),skip(repeated(m)),
        hint(skip?Hint{}:m.read()),r(hint),a(skip?Proposal{}:b.table.lookup(m,hint,11)){}
    U prob(){
        raw=base.tree.prob(mem.h,p);
        U v=r.predict(base.gate,p,k,raw);
        return base.table.predict(a,p,k,v,r.surprise);
    }
    void accept(U y){r.accept(y,raw);p=(p<<1)|y;++k;}
};
inline int scaled(int value,U code){
    if(!code)return 0;
    int n=std::abs(value)<<code;
    return value>=0?n:-n;
}
struct Net {
    std::vector<int8_t> w=std::vector<int8_t>(nweights);
    Byte gain[banks]{};
    void write(const std::string& path) const {
        std::ofstream f(path,std::ios::binary);
        f.write((const char*)w.data(),nweights);
        f.write((const char*)gain,banks);
        f.close();
        if(!f)throw std::runtime_error("export");
    }
    void load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        if(!f.read((char*)w.data(),nweights) || !f.read((char*)gain,banks) || f.peek()!=EOF ||
           *std::max_element(gain,gain+banks)>5)throw std::runtime_error("read");
    }
    int delta(const Features& f,U p,U use=15) const {
        int x=0;
        for(U b=0;b<banks;b++) if(f.active[b] && (use&(1u<<b)))
            x+=scaled(w[f.addr(b,p)],gain[b]);
        return std::clamp(x,-1024,1024);
    }
};
}
