#pragma once
#include "memory.hpp"

namespace a15 {
using namespace a11;
constexpr U buckets=(1u<<17)-1024, slots=buckets*4, actions=16384;
constexpr Big keymask=(Big(1)<<56)-1;

// A permutation on 56 bits. The extra four bytes are mixed separately.
inline Big mix(Big x){
    x^=x>>23;
    x=(x+(x<<13))&keymask;
    x^=x>>17;
    x=(x+(x<<7))&keymask;
    x^=x>>31;
    x=(x+(x<<29))&keymask;
    x^=x>>11;
    return x;
}
inline Big key(Big recent,U older){return mix((recent&keymask)^mix(older));}
inline U bucket(Big x){return x&131071;}

struct Proposal {
    U word=0,group=0;
    bool present() const {return word!=0;}
    bool applies(U p,U k) const {return (word>>(8-k))==p;}
    U bit(U k) const {return (word>>(7-k))&1;}
    U address(U k,U q,U surprise) const {
        U prob=bit(k)?q:scale-q;
        U band=(prob>=8192)+(prob>=16384)+(prob>=32768);
        U cost=surprise<2?surprise:surprise<4?2:3;
        return (group<<7)|(k<<4)|(cost<<2)|band;
    }
};
struct Table {
    std::vector<Big> cells=std::vector<Big>(slots);
    std::array<Byte,actions> gate{};
    Proposal find(Big x,const Hint& hint) const {
        U j=bucket(x);
        if(j>=buckets) return {};
        for(U i=j<<2;i<(j<<2)+4;i++){
            Big w=cells[i];
            if(!w) break;
            if(w>>16==x>>17){
                U v=w&255,meta=(w>>8)&31;
                U relation=!hint.length?0:hint.value!=v?1:hint.length<8?2:3;
                return {256+v,(meta<<2)|relation};
            }
        }
        return {};
    }
    Proposal lookup(const Memory& mem,const Hint& hint,U width) const {
        if(mem.pos<width) return {};
        U older=0;
        if(width==11) for(U i=11;i>=8;i--) older=(older<<8)|mem.previous(i);
        return find(key(mem.h,older),hint);
    }
    U predict(Proposal a,U prefix,U k,U q,U surprise) const {
        if(!a.applies(prefix,k)) return q;
        return adjust(q,a.bit(k),gate[a.address(k,q,surprise)]);
    }
    void save(const std::string& path) const {
        std::ofstream f(path,std::ios::binary);
        f.write((const char*)cells.data(),slots*8);
        f.write((const char*)gate.data(),actions);
        f.close();
        if(!f) throw std::runtime_error("write");
    }
    void load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        if(!f.read((char*)cells.data(),slots*8) || !f.read((char*)gate.data(),actions)
            || f.peek()!=EOF || *std::max_element(gate.begin(),gate.end())>15)
            throw std::runtime_error("table");
    }
};
static_assert(slots*8+sizeof(Table)+sizeof(Proposal)<=4*M);
}
