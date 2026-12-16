#pragma once
#include "features.hpp"
namespace a10 {
// For a split, op bit 6 selects a 64-bit register and the lower six
// bits select one history bit. Only the lowest 56 register bits are used.
struct State {
    Big reg[2]{};
    void push(U x,const Code& code) {
        reg[0]=(reg[0]<<8)|x;
        reg[1]=(reg[1]<<8)|code[x];
    }
};
struct Extended {
    Model m{7,std::vector<U>(256)};
    Code code{};
    bool extra=false;
    template<bool count=false>
    U predict(const State& state,U p,Big* tests=nullptr) const {
        U w=m.tree[p];
        while(w>>31){
            U op=(w>>24)&127;
            if constexpr(count) ++tests[op];
            w=m.tree[(w&history)+((state.reg[op>>6]>>(op&63))&1)];
        }
        return w;
    }
    void save(const std::string& path) const {
        if(!extra){m.save(path);return;}
        std::ofstream f(path,std::ios::binary);
        U head[]={a08::magic,7,U(m.tree.size()),256};
        f.write((char*)head,sizeof(head));
        f.write((char*)m.tree.data(),m.tree.size()*4);
        f.write((char*)code.data(),code.size());
        f.close();
        if(!f) throw std::runtime_error("save");
    }
    static Extended load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        U h[4]{};
        if(!f.read((char*)h,sizeof(h)) || h[0]!=a08::magic || h[1]!=7 || h[2]<256 ||
           h[2]>M || (h[3]!=256 && h[3])) throw std::runtime_error("header");
        Extended e;
        e.extra=h[3]!=0;
        auto& v=e.m.tree;
        v.resize(h[2]);
        if(!f.read((char*)v.data(),h[2]*4) || !f.read((char*)e.code.data(),h[3]) ||
           e.code[0] || f.peek()!=EOF) throw std::runtime_error("size");
        for(U i=1;i<h[2];i++){
            U w=v[i],left=w&history,op=(w>>24)&127;
            if(w>>31 ? left<=i || left>=h[2]-1 || (op&63)>=56 || (!e.extra && op>=64)
                       : !w || w>=scale) throw std::runtime_error("node");
        }
        return e;
    }
};
}
