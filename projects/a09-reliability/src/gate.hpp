#pragma once
#include "model.hpp"

namespace a09 {
using namespace a08;
constexpr U actions=10, cells=4096;

// Action 0 is long, 9 is short. Weighted means round down.
inline U mix(U w,U n,U a) {
    if(!a) return w;
    if(a<=6) {U s=7-a;return ((w<<s)-w+n)>>s;}
    if(a<=8) {U s=a-5;return ((n<<s)-n+w)>>s;}
    return n;
}

inline U bucket(U q){
    return (q<16384)+(q<8192)+(q<4096)+(q<2048)+(q<1024)+(q<512)+(q<256);
}
inline U confidence(U q){return bucket(std::min(q,scale-q));}
inline int surprise(U q,U y){
    U actual=y?q:scale-q;
    return int(bucket(actual))+(actual<32768);
}

struct Signal {
    // Signed excess surprise for already revealed bits in this byte only.
    int excess=0;
    U address(U w,U n,U support) const {
        U base=(((w^n)>>15)<<6)|(confidence(w)<<3)|confidence(n);
        U band=U(std::clamp(excess+3,0,7));
        return (base<<5)|(band<<2)|support;
    }
    void accept(U w,U n,U y){excess+=surprise(w,y)-surprise(n,y);}
};

inline U leaf(const Model& m,Big h,U prefix){
    U i=prefix;
    while(m.tree[i]>>31){
        U node=m.tree[i];
        i=(node&history)+((h>>((node>>24)&63))&1);
    }
    return i;
}

using Table=std::array<Byte,cells>;
struct Pair {
    Model near,wide;
    Table gate;
    // Three adjacent files in a bundle: unchanged short tree, supported
    // long tree (two otherwise unused bits per leaf), and one byte per gate.
    static Pair load(const std::string& shortfile,const std::string& prefix){
        Pair m{Model::load(shortfile),{},{}};
        auto& tree=m.wide;
        std::ifstream f(prefix+".supported",std::ios::binary);
        U h[4]{};
        if(!f.read((char*)h,sizeof(h)) || h[0]!=a08::magic || h[1]!=7 ||
           h[2]!=(512*1024-16)/4 || h[3] || m.near.window!=3 || m.near.tree.size()!=(128*1024-16)/4)
            throw std::runtime_error("bundle");
        tree.window=7;
        tree.tree.resize(h[2]);
        if(!f.read((char*)tree.tree.data(),4*h[2]) || f.peek()!=EOF) throw std::runtime_error("length");
        for(U i=1;i<h[2];i++){
            auto w=tree.tree[i],left=w&history;
            if(w>>31 ? left<=i || left>=h[2]-1 || ((w>>24)&127)>=56 : !Q(w) || w>=(1u<<18))
                throw std::runtime_error("tree");
        }
        auto raw=bytes(prefix+".gate");
        if(raw.size()!=cells || *std::max_element(raw.begin(),raw.end())>=actions)
            throw std::runtime_error("table");
        std::copy(raw.begin(),raw.end(),m.gate.begin());
        return m;
    }
};
}
