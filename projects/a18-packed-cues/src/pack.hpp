#pragma once
#include "cue.hpp"

namespace a18 {
using namespace a17;
constexpr int8_t values[]={0,2,5,9,15,24,38,64,0,-2,-5,-9,-15,-24,-38,-64};
inline U code(int v){
    U k=0;
    for(U j=1;j<8;j++)if(std::abs(std::abs(v)-values[j])<std::abs(std::abs(v)-values[k]))k=j;
    return k && v<0?k+8:k;
}
struct Pack {
    std::vector<Byte> w=std::vector<Byte>(nweights);
    Byte gain[banks*2]{};
    void pack(const Net& near,const Net& far){
        for(U i=0;i<nweights;i++)w[i]=code(near.w[i])|(code(far.w[i])<<4);
        for(U j=0;j<banks;j++){gain[j]=near.gain[j];gain[banks+j]=far.gain[j];}
    }
    int part(const Features& f,U p,bool far) const {
        int x=0;
        for(U b=0;b<banks;b++)if(f.active[b]){
            U idx=f.addr(b,p),v=far?w[idx]>>4:w[idx]&15;
            x+=scaled(values[v],gain[b+(far?banks:0)]);
        }
        return x;
    }
    void save(const std::string& path)const{
        std::ofstream f(path,std::ios::binary);
        f.write((const char*)w.data(),nweights);
        f.write((const char*)gain,2*banks);
        f.close();
        if(!f)throw std::runtime_error("export");
    }
    void load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        if(!f.read((char*)w.data(),nweights) || !f.read((char*)gain,2*banks) || f.peek()!=EOF ||
           *std::max_element(gain,gain+2*banks)>5)throw std::runtime_error("read");
    }
};
inline int clamp(int x){return std::clamp(x,-1024,1024);}
}
