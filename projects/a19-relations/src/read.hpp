#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace a19 {
using U=uint32_t;
using Byte=uint8_t;
using Row=std::array<uint64_t,8>;
static_assert(sizeof(Row)==64);
inline U mix(U x){
    x+=x<<10;x^=x>>6;x+=x<<3;x^=x>>11;x+=x<<15;x^=x>>16;x+=x<<7;x^=x>>13;
    return x;
}
inline bool letter(U x){return (x|32)>='a' && (x|32)<='z';}
struct Net {
    U n=0,salt=0,mask=0;
    std::vector<Row> data;
    void load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        if(!f.read((char*)&n,4) || !f.read((char*)&salt,4) || n==0 || n>100000)throw std::runtime_error("header");
        data.resize(3*n);
        if(!f.read((char*)data.data(),data.size()*64) || f.peek()!=EOF)throw std::runtime_error("rows");
        mask=0;
        while(mask<n-1)mask=(mask<<1)|1;
    }
    U slot(U x)const{
        U z=mix(x^salt);
        while((z&mask)>=n)z=mix(z+0x9e3779b9);
        return z&mask;
    }
    bool read(U key,Row& out)const{
        const auto& a=data[slot(key^0x67d0273b)];
        const auto& b=data[n+slot(key^0xe31ca6d1)];
        const auto& c=data[n+n+slot(key^0x2a62446d)];
        for(U j=0;j<8;j++)out[j]=a[j]^b[j]^c[j];
        U k=(out[0]>>32)&255;
        return U(out[0])==mix(key^0xb795451b) && k>0 && k<=59;
    }
    U locate(const Byte* p,U size,Row& out)const{
        U best=0,priority=0;
        Row r;
        for(U i=0;i<size;){
            if(!letter(p[i])){i++;continue;}
            U end=i,key=1,kind=2;
            while(end<size && letter(p[end])){
                key=(key<<5)|(p[end]&31);
                if(p[end]&32)kind=1;
                ++end;
            }
            if(end-i>=3 && end-i<=6 && kind>=priority && read(key,r)){
                best=key;
                priority=kind;
                out=r;
            }
            i=end;
        }
        return best;
    }
};
inline std::string answer(const Row& r){
    return std::string((const char*)r.data()+5,(r[0]>>32)&255);
}
}
