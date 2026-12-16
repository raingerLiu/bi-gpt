#pragma once
#include "model.hpp"
#include <ctime>

namespace a07 {
using namespace a06;
using Byte = uint8_t;
inline Big ns(clockid_t id=CLOCK_PROCESS_CPUTIME_ID) {
    timespec t{};
    if(clock_gettime(id,&t)) throw std::runtime_error("clock");
    return Big(t.tv_sec)*1000000000+t.tv_nsec;
}
inline U random_word(U& x) {
    x^=x<<13; x^=x>>17; x^=x<<5;
    return x;
}

// Store the A06 packed tree followed by a fixed 192-byte bank of shift gates.
// mode 1 uses the first eight gates and eight additional learned distances.
enum Mode : U {LOCAL,LAG,MATCH};
constexpr U gate_count=6*4*8;
struct Model32 {
    std::vector<U> tree;
    Mode mode=LOCAL;
    Byte shifts[gate_count]{}, lag[8]{};
    U local(U hist,U prefix) const {
        if(tree.empty()) return scale>>1; // synthetic only
        U w=tree[prefix];
        while(w>>31) w=tree[(w&history)+((hist>>((w>>24)&31))&1u)];
        return w;
    }
    void save(const std::string& path) const {
        Header h{0x37414742u,mode,U(tree.size()),gate_count};
        std::ofstream out(path,std::ios::binary);
        out.write((const char*)&h,sizeof(h));
        out.write((const char*)tree.data(),tree.size()*4);
        out.write((const char*)shifts,gate_count);
        out.write((const char*)lag,8);
        out.close();
        if(!out) throw std::runtime_error("save");
    }
    static Model32 load(const std::string& path) {
        Model32 m;
        std::ifstream f(path,std::ios::binary);
        Header h{};
        if(!f.read((char*)&h,sizeof(h)) || h.magic!=0x37414742u || h.kind>MATCH ||
           h.sets!=gate_count || h.length<256 || h.length>32714) throw std::runtime_error("header");
        m.mode=Mode(h.kind);
        m.tree.resize(h.length);
        if(!f.read((char*)m.tree.data(),4*h.length) || !f.read((char*)m.shifts,gate_count)
           || !f.read((char*)m.lag,8) || f.peek()!=EOF) throw std::runtime_error("size");
        for(U j=1;j<h.length;j++){
            U w=m.tree[j], left=w&history;
            if(w>>31 ? left<=j || left>=h.length-1 || ((w>>24)&127)>23 : !w || w>=scale)
                throw std::runtime_error("tree");
        }
        for(U v:m.shifts) if(v>15) throw std::runtime_error("shift");
        for(U v:m.lag) if(v>32 || (v && v<4)) throw std::runtime_error("lag");
        return m;
    }
};

struct Hint {
    U candidate=0, offset=0;
    // candidate zero denotes no match. Real bytes include the prefix sentinel.
    bool active(U p,U k) const {return (candidate>>(8-k))==p;}
    U bit(U k) const {return (candidate>>(7-k))&1;}
};
struct State {
    Byte ring[32]{}, runs[32]{};
    U hist=0, n=0, head=0;
    Byte get(U d) const {return ring[(head-d)&31];}
    void push(Byte x) {
        for(U d=1;d<32;d++)
            runs[d]=(d<=n && get(d)==x)?std::min(U(runs[d])+1,32-d):0;
        ring[head]=x; head=(head+1)&31; n=std::min(n+1,32u);
        hist=next_hist(hist,x);
    }
    Hint match(U window=32) const {
        U best=0, distance=0;
        for(U d=1;d<window;d++) {
            U len=std::min(U(runs[d]),window-d);
            if(len>best) {best=len;distance=d;}
        }
        if(!best) return {};
        U bin=best<=4?best-1:best<=7?4:5;
        U age=distance<=3?0:distance<=8?1:distance<=16?2:3;
        return {256u+get(distance),(bin<<5)|(age<<3)};
    }
    Hint fixed(U d,U window=32) const {
        if(!d || d>n || d>window) return {};
        return {256u+get(d),0};
    }
};

// In candidate coordinates r=P(bit differs). Reduce r by a learned shift.
inline U residual(U r,U s) {
    if(!s) return r;
    return s<=10 ? r-(r>>(11-s)) : std::max(1u,r>>(s-9));
}
inline U adjust(U q,U bit,U s) {
    return bit ? scale-residual(scale-q,s) : residual(q,s);
}
inline U predict(const Model32& m,U q,U p,U k,Hint h) {
    return h.active(p,k)?adjust(q,h.bit(k),m.shifts[h.offset+k]):q;
}
} // namespace a07
