// Retrospective controls. Floating point appears only in the n-gram reference scorer.
#include "learner.hpp"
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
using namespace a05;

struct Table {
    struct Count { U n=0, distinct=0; };
    std::unordered_map<U,Count> contexts;
    std::unordered_map<U,U> entries;

    void learn(U key, U x) {
        auto &c=contexts[key];
        ++c.n;
        if (!entries[(key<<8)|x]++) ++c.distinct;
    }

    double prob(U key,U x,double previous,bool base) const {
        auto c=contexts.find(key);
        if(c==contexts.end()) return previous;
        auto f=entries.find((key<<8)|x);
        U v=f==entries.end()?0:f->second;
        if(base) return (v+0.5)/(c->second.n+128.0);
        U u=c->second.distinct;
        return (v+u*previous)/(u+c->second.n);
    }
};

int main(int argc,char** argv) {
    if(argc!=6) return 2;
    std::vector<Sample> pool(32768);
    std::ifstream input(argv[1],std::ios::binary);
    if(!input.read((char*)pool.data(),pool.size()*sizeof(Sample))) return 3;
    Learner model;
    U n=std::stoul(argv[2]);
    if(n<warm || n>8192) return 4;
    for(U i=0;i<n;++i) model.update(pool[i<warm?i:warm+(i-warm)*fan]);
    std::ofstream out(argv[3],std::ios::binary);
    out.write((char*)model.nodes.data(),model.nodes.size()*sizeof(Node));out.close();
    if(!out) return 5;
    std::ifstream ids(argv[4],std::ios::binary);
    Table tables[4];
    constexpr U masks[]={0,255,65535,16777215};
    for(U i=0;i<updates;++i) {
        U j;
        if (!ids.read((char*)&j,sizeof(j)) || j>=pool.size()) return 6;
        U ctx=0;
        for(auto x:pool[j].visible) ctx=(ctx<<8)|x;
        for(auto x:pool[j].hidden) {
            for(U k=0;k<4;++k) tables[k].learn(ctx&masks[k],x);
            ctx=(ctx<<8)|x;
        }
    }
    std::ifstream file(argv[5],std::ios::binary);
    U count=0,len=0,ctx=0;
    double loss[4]{};
    for(int x=file.get();x!=EOF;x=file.get()) {
        if(!x) {len=ctx=0;continue;}
        double p=1/256.0;
        for(U k=0;k<4;++k) {
            if (k<=len) p=tables[k].prob(ctx&masks[k],x,p,k==0);
            loss[k]-=std::log2(p);
        }
        ctx=(ctx<<8)|x; ++count; ++len;
    }
    if(!count || file.bad()) return 7;
    std::cout<<std::setprecision(16)<<count;
    for(auto v:loss) std::cout<<' '<<v/count;
    std::cout<<'\n';
}
