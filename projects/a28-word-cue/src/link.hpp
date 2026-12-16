#pragma once
#include "pack.hpp"
#include <array>
namespace link28 {
using namespace a18;
constexpr U rows=1<<22,capacity=rows<<1,classes=20;
constexpr Big mask42=(Big(1)<<42)-1;
inline Big mix64(Big x){
    x^=x>>31;x+=x<<21;x^=x>>22;x+=x<<13;x^=x>>25;
    x+=x<<4;x^=x>>19;x+=x<<12;x^=x>>28;x+=x<<17;x^=x>>27;
    return x;
}
struct Cues {
    Big cap=0,recent=0;
    U len=0,fragment=1;
    explicit Cues(const MultiMemory& m){
        U limit=std::min(m.pos,64u);
        while(len<limit && letter(m.previous(len+1))){
            if(len==3)return;
            fragment=(fragment<<5)|(m.previous(++len)&31);
        }
        // d is the right delimiter at the start of a backwards scan.
        for(U d=len+1;d<limit;){
            if(letter(m.previous(d)))throw std::runtime_error("delimiter");
            U a=++d;
            Big h=1;
            while(d<=limit && letter(m.previous(d))){
                h=((h<<5)+h)^(m.previous(d)|32);
                ++d;
            }
            if(d>limit)break;
            if(d-a<3 || d-a>24)continue;
            if(!recent)recent=h?h:1;
            if(m.previous(d-1)<='Z'){cap=h?h:1;break;}
        }
    }
    Big key(bool topical,U p,U k)const{
        U tail=(1u<<(k-3))|(p&((1u<<(k-3))-1));
        return mix64(mix64(topical?cap:recent)^(Big(fragment)<<6)^tail);
    }
    bool active(U p,U k)const{
        return cap && k>=3 && ((p>>(k-3))>>1)==5;
    }
};
inline U slot(Big key){return (U(key)&(rows-1))<<1;}
inline Big tag(Big key){return key>>22;}
struct Model28 {
    std::vector<Big> slots=std::vector<Big>(capacity);
    std::array<Byte,classes> gain{};
    void save(const std::string& path)const{
        std::ofstream f(path,std::ios::binary);
        f.write((const char*)slots.data(),capacity*8);
        f.write((const char*)gain.data(),classes);
        f.close();if(!f)throw std::runtime_error("save");
    }
    void load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        if(!f.read((char*)slots.data(),capacity*8)||!f.read((char*)gain.data(),classes)||
           f.peek()!=EOF||*std::max_element(gain.begin(),gain.end())>5)throw std::runtime_error("load");
        for(Big x:slots)if(x && ((x>>48)&255)>=classes)throw std::runtime_error("group");
    }
    Big find(Big key)const{
        for(U j=slot(key);j<slot(key)+2;j++){
            Big v=slots[j];
            if(v && (v&mask42)==tag(key))return v;
        }
        return 0;
    }
    static int value(Big v){return int(v>>56)-96;}
    static U group(Big v){return (v>>48)&255;}
    int delta(Big v)const{return v?clamp(scaled(value(v),gain[group(v)])):0;}
    U correct(const Odds& odds,U q,const Cues& cue,bool top,U p,U k)const{
        if(!cue.active(p,k))return q;
        return odds.apply(q,delta(find(cue.key(top,p,k))));
    }
};
}
