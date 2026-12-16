#pragma once
#include "common.hpp"
#include <array>
#include <ctime>
#include <fstream>
#include <stdexcept>
#include <string>

namespace a08 {
using namespace a06;
using Byte=uint8_t;
constexpr U magic=0x38414742u;
constexpr U M=1u<<20;
constexpr Big mask=(Big(1)<<56)-1;
inline Big ns(clockid_t id=CLOCK_PROCESS_CPUTIME_ID) {
    timespec t{};
    if(clock_gettime(id,&t)) throw std::runtime_error("clock");
    return Big(t.tv_sec)*1000000000+t.tv_nsec;
}

inline std::vector<Byte> bytes(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    auto n=f.tellg();
    if(n<=0 || n>16*M) throw std::runtime_error("input size");
    std::vector<Byte> v(n);
    f.seekg(0);
    if(!f.read((char*)v.data(),n)) throw std::runtime_error("read");
    return v;
}

template<typename F>
void docs(const std::vector<Byte>& v,F fn){
    for(size_t i=0;i<v.size();){
        size_t start=i;
        while(i<v.size() && v[i]) ++i;
        if(i==start || i+8>v.size()) throw std::runtime_error("empty or incomplete document");
        for(U j=0;j<8;j++) if(v[i+j]) throw std::runtime_error("separator");
        fn(v.data()+start,U(i-start));
        i+=8;
    }
}

struct Model {
    U window;
    std::vector<U> tree;
    U prob(Big h,U p) const {
        U node=tree[p];
        while(node>>31) node=tree[(node&history)+((h>>((node>>24)&63))&1)];
        return node;
    }
    void save(const std::string& path) const {
        std::ofstream f(path,std::ios::binary);
        U head[]={magic,window,U(tree.size()),0};
        f.write((char*)head,sizeof(head));
        f.write((char*)tree.data(),tree.size()*4);
        f.close();
        if(!f) throw std::runtime_error("save");
    }
    static Model load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        U h[4]{};
        if(!f.read((char*)h,sizeof(h)) || h[0]!=magic || (h[1]!=3 && h[1]!=7)
           || h[2]<256 || h[2]>M || h[3]) throw std::runtime_error("header");
        Model m{h[1],std::vector<U>(h[2])};
        if(!f.read((char*)m.tree.data(),h[2]*4) || f.peek()!=EOF) throw std::runtime_error("size");
        for(U i=1;i<h[2];i++){
            auto w=m.tree[i], left=w&history;
            if(w>>31 ? left<=i || left>=h[2]-1 || ((w>>24)&127)>=m.window*8 : !w || w>=scale)
                throw std::runtime_error("node");
        }
        return m;
    }
};
}
