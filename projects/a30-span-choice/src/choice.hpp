#pragma once
#include "beam.hpp"
#include <cstring>
#include <iostream>
namespace a30 {
using namespace a29;
constexpr U dims=768;
struct Entry30 {
    Byte key[24]{},text[21]{};
    U a=0,b=0,c=0;
    int lift=0;
    U size()const{
        U i=0;
        while(i<21 && text[i])i++;
        return i;
    }
    U cell(U dist,I prior)const{
        U support=(c>=4)+(c>=8)+(c>=16);
        U share=((c<<6)>=a)+((c<<4)>=a)+((c<<2)>=a);
        U strength=(lift>=2)+(lift>=4)+(lift>=8);
        U age=(dist>12)+(dist>24);
        constexpr I unit=a06::tree_detail::unit;
        U confidence=(prior>=6*unit)+(prior>=10*unit)+(prior>=14*unit);
        U id=(support<<4)|(share<<2)|strength;
        return (((id<<1)+id+age)<<2)|confidence;
    }
};
struct Key{
    Byte x[24]{};
    U dist=0;
    explicit Key(const MultiMemory& m){
        if(!m.pos || m.previous(1)!=32)return;
        U n=std::min(64u,m.pos);
        for(U d=1;d<n;){
            U stop=++d;
            while(d<=n && letter(m.previous(d)))d++;
            if(d>n)break;
            if(d-stop>=3 && d-stop<=24 && m.previous(d-1)<='Z'){
                dist=d-1;
                for(U i=0;i<d-stop;i++)x[i]=m.previous(dist-i)|32;
                return;
            }
        }
    }
};
struct Table30{
    std::vector<Entry30> words;
    std::array<Byte,dims> gate{};
    void load(const std::string& path){
        auto input=bytes(path);
        if(input.size()%61)throw std::runtime_error("table size");
        for(U i=0;i<input.size();i+=61){
            Entry30 e;
            std::memcpy(e.key,&input[i],24);
            std::memcpy(e.text,&input[i+24],21);
            U tmp[4];
            std::memcpy(tmp,&input[i+45],16);
            e.a=tmp[0];e.b=tmp[1];e.c=tmp[2];e.lift=int32_t(tmp[3]);
            if(e.c && (e.c<2||e.size()<4||e.size()>21||letter(e.text[e.size()-1])))throw std::runtime_error("entry");
            if(!words.empty()&&std::memcmp(words.back().key,e.key,24)>=0)throw std::runtime_error("order");
            words.push_back(e);
        }
    }
    void policy(const std::string& path){
        auto v=bytes(path);
        if(v.size()!=dims||*std::max_element(v.begin(),v.end())>1)throw std::runtime_error("gate");
        std::copy(v.begin(),v.end(),gate.begin());
    }
    const Entry30* find(const Key& k)const{
        if(!k.dist)return nullptr;
        auto it=std::lower_bound(words.begin(),words.end(),k,[](const Entry30& e,const Key& q){
            return std::memcmp(e.key,q.x,24)<0;
        });
        if(it==words.end()||!it->c||std::memcmp(it->key,k.x,24))return nullptr;
        return &*it;
    }
};
inline U lower(U c){return c>='A' && c<='Z'?c|32:c;}
inline bool hit(const Byte* p,const Byte* x){
    for(U i=0;i<3;i++)if(lower(p[i])!=lower(x[i]))return false;
    return true;
}
inline void unpack(U bits,Byte* dest){
    for(U i=0;i<4;i++)dest[i]=Byte(bits>>(24-8*i));
}
}
