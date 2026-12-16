#pragma once
#include "model.hpp"

namespace a11 {
using namespace a08;
constexpr U cells=15360;
constexpr U horizon=8192;

struct Hint {
    U distance=0,length=0,consensus=0,value=0;
    U age() const {
        return distance<=32?0:distance<=128?1:distance<=512?2:distance<=2048?3:4;
    }
    U level() const {
        return length<=5?length-3:length<8?3:length<12?4:length<16?5:length<24?6:7;
    }
};

struct Memory {
    U head[16384]{},link[horizon]{};
    Byte ring[16384]{};
    Big h=0;
    U pos=0;

    U slot() const {
        U x=h&history;
        x^=x<<13; x^=x>>17; x^=x<<5;
        return (x^(x>>14))&16383;
    }
    Byte previous(U d) const {return ring[(pos-d)&16383];}

    // Positions are stored as index+1. Do not insert the candidate until
    // its byte has been observed. The key ends immediately before that byte.
    void push(Byte x) {
        if(pos>=3){
            U& bucket=head[slot()];
            link[pos&(horizon-1)]=bucket;
            bucket=pos+1;
        }
        ring[pos&16383]=x;
        h=(h<<8)|x;
        ++pos;
    }
    Hint read(U window=horizon) const {
        Hint best;
        if(pos<4) return best;
        U entry=head[slot()];
        for(U tries=0;entry && tries<8;tries++){
            U j=entry-1,d=pos-j;
            if(d+3>window) break;
            U limit=std::min(32u,std::min(j,window-d)),n=0;
            while(n<limit && previous(1+n)==previous(d+1+n)) ++n;
            if(n>=3){
                U value=previous(d);
                if(n>best.length) best={d,n,0,value};
                else if(n==best.length) {
                    if(value!=best.value) best.consensus=2;
                    else if(!best.consensus) best.consensus=1;
                }
            }
            entry=link[j&(horizon-1)];
        }
        return best;
    }
};
static_assert(sizeof(Memory)==112*1024+16);

// Probability mass for the bit opposite to the candidate. No rounding to 0.
inline U adjust(U q,U b,U action){
    if(!action) return q;
    U r=b?scale-q:q;
    r=action<=10?r-(r>>(11-action)):std::max(1u,r>>(action-9));
    return b?scale-r:r;
}

struct Gate {
    std::array<Byte,cells> action{};
    void save(const std::string& path) const {
        std::ofstream f(path,std::ios::binary);
        f.write((const char*)action.data(),cells);
        f.close();
        if(!f) throw std::runtime_error("save");
    }
    static Gate load(const std::string& path){
        Gate g;
        auto v=bytes(path);
        if(v.size()!=cells || *std::max_element(v.begin(),v.end())>15) throw std::runtime_error("actions");
        std::copy(v.begin(),v.end(),g.action.begin());
        return g;
    }
};
static_assert(sizeof(Gate)==cells);
struct Readout {
    U value=0,base=0,vote=0,surprise=0;
    explicit Readout(const Hint& hint){
        if(!hint.length) return;
        value=256+hint.value;
        U l=hint.level();
        base=(l<<2)+l+hint.age();
        vote=hint.consensus;
    }
    bool applies(U p,U k) const {return (value>>(8-k))==p;}
    U bit(U k) const {return (value>>(7-k))&1;}
    U address(U k,U q) const {
        U cost=surprise<2?surprise:surprise<4?2:3;
        U x=(base<<5)|(k<<2)|cost;
        U prob=bit(k)?q:scale-q;
        U band=(prob>=8192)+(prob>=16384)+(prob>=32768);
        return (((x<<1)+x+vote)<<2)|band;
    }
    U predict(const Gate& gate,U p,U k,U q) const {
        if(!applies(p,k)) return q;
        return adjust(q,bit(k),gate.action[address(k,q)]);
    }
    void accept(U y,U q){
        U prob=y?q:scale-q;
        surprise+=(prob<32768)+(prob<16384)+(prob<8192)+(prob<4096);
    }
};
}
