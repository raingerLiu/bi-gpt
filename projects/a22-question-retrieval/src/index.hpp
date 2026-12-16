#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>
#include <sys/resource.h>

namespace a22 {
using U=uint32_t;
using Big=uint64_t;
using B=uint8_t;
inline Big nanos(clockid_t kind=CLOCK_PROCESS_CPUTIME_ID){
    timespec t{};
    if(clock_gettime(kind,&t))throw std::runtime_error("clock");
    return Big(t.tv_sec)*1000000000+t.tv_nsec;
}
inline long peak(){
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r))throw std::runtime_error("usage");
    return r.ru_maxrss;
}
inline U fold(U c){return c>='A'&&c<='Z'?c+32:c;}
inline bool valid(U c){return (c>='0'&&c<='9')||(fold(c)>='a'&&fold(c)<='z');}
constexpr U N=1u<<22;
inline U addr(const B* p,U n){
    U h=0;
    for(U i=0;i<n;i++){h+=fold(p[i]);h+=h<<10;h^=h>>6;}
    h+=h<<3;h^=h>>11;h+=h<<15;
    return (h^(h>>16))&(N-1);
}
inline U stem(const B* p,U n){
    if(n>4 && fold(p[n-1])=='s' && fold(p[n-2])!='s')--n;
    return n;
}
template<class F> void spans(const B* p,U n,F visit){
    for(U j=0;j<n;){
        if(!valid(p[j])){j++;continue;}
        U i=j++;
        while(j<n && valid(p[j]))j++;
        if(j-i>=3 && j-i<=32) visit(i,stem(p+i,j-i));
    }
}
inline bool match(const B* p,const std::string& s){
    U j=0;
    while(valid(p[j]))j++;
    if(stem(p,j)!=s.size())return false;
    for(U i=0;i<s.size();i++)if(fold(p[i])!=U(s[i]))return false;
    return true;
}
struct Index {
    std::vector<B> text;
    std::vector<U> start,head,pos,page;
    explicit Index(const std::string& path){
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        auto n=f.tellg();
        if(n<8 || n>0xefffffffLL)throw std::runtime_error("size");
        f.seekg(0);
        text.resize(n);
        if(!f.read((char*)text.data(),n) || text.back())throw std::runtime_error("read");
    }
    void fit(){
        for(U i=0;i<text.size();){
            start.push_back(i);
            U j=i;
            while(i<text.size() && text[i])i++;
            if(i==j || i+8>text.size())throw std::runtime_error("framing");
            for(U k=0;k<8;k++)if(text[i++])throw std::runtime_error("separator");
        }
        start.push_back(text.size());
        head.resize(N+1);
        spans(text.data(),text.size(),[&](U i,U n){head[addr(text.data()+i,n)+1]++;});
        for(U i=0;i<N;i++)head[i+1]+=head[i];
        pos.resize(head.back());
        auto ptr=head;
        spans(text.data(),text.size(),[&](U i,U n){pos[ptr[addr(text.data()+i,n)]++]=i;});
    }
    void save(const std::string& path)const{
        std::ofstream f(path,std::ios::binary);
        U meta[]={0x22310001,U(text.size()),U(start.size()),U(pos.size())};
        f.write((char*)meta,sizeof(meta));
        for(auto p:{&start,&head,&pos})f.write((char*)p->data(),p->size()*4);
        f.close();if(!f)throw std::runtime_error("save");
    }
    void load(const std::string& path){
        std::ifstream f(path,std::ios::binary);
        U a[4];
        if(!f.read((char*)a,sizeof(a)) || a[0]!=0x22310001 || a[1]!=text.size() ||
           a[2]>a[1]/8+1 || a[3]>a[1]/3)throw std::runtime_error("header");
        start.resize(a[2]);head.resize(N+1);pos.resize(a[3]);
        for(auto p:{&start,&head,&pos})if(!f.read((char*)p->data(),p->size()*4))throw std::runtime_error("array");
        if(f.peek()!=EOF || start.size()<2 || start.front()!=0 || start.back()!=text.size()
            || head.back()!=pos.size() || head[0]!=0 || !std::is_sorted(start.begin(),start.end())
            || !std::is_sorted(head.begin(),head.end()))throw std::runtime_error("malformed");
        U d=0;
        for(U i=0;i<text.size();i+=4096){
            while(start[d+1]<=i)d++;
            page.push_back(d);
        }
    }
    U doc(U x)const{
        U j=page.at(x>>12);
        while(start.at(j+1)<=x)j++;
        return j;
    }
};
}
