#pragma once
#include "model.hpp"
#include <queue>
#include <tuple>

namespace a10 {
using namespace a08;
using Code=std::array<Byte,256>;
enum Mode : U {RAW,SHUFFLE,SHARED};

// Integer entropy cost in Q18. Cache n log n for repeated histogram counts.
struct Entropy {
    std::vector<int64_t> values;
    explicit Entropy(U max_n):values(max_n+1){}
    int64_t operator()(U n) {
        if(n<=1) return 0;
        auto& value=values[n];
        if(value) return value;
        U exponent=31-__builtin_clz(n);
        Big x=Big(n)<<(31-exponent);
        U q=exponent;
        for(U i=0;i<18;i++){
            x=(x*x)>>31;
            q<<=1;
            if(x>>32) {x>>=1;q|=1;}
        }
        return value=int64_t(n)*q;
    }
};

struct Cluster {
    std::array<U,512> counts{};
    U freq=0, left=0, right=0;
    int64_t cost=0;
    bool live=false;
    U one=0, zero=0;
};

struct Learner {
    using Candidate=std::tuple<int64_t,U,U>;
    std::priority_queue<Candidate,std::vector<Candidate>,std::greater<Candidate>> candidates;
    std::vector<Cluster> nodes=std::vector<Cluster>(512);
    Entropy mass;
    explicit Learner(const std::vector<Byte>& raw):mass(raw.size()) {
        docs(raw,[&](const Byte* p,U n){
            for(U j=0;j<n;j++){
                Cluster& c=nodes[p[j]];
                ++c.freq;
                if(j) {++c.counts[p[j-1]];++c.left;}
                if(j+1<n) {++c.counts[256+p[j+1]];++c.right;}
            }
        });
    }

    int64_t joint(const Cluster& a,const Cluster& b){
        int64_t cost=mass(a.left+b.left)+mass(a.right+b.right);
        for(U i=0;i<512;i++) cost-=mass(a.counts[i]+b.counts[i]);
        return cost;
    }
    void insert(U i) {
        auto& node=nodes[i];
        node.live=true;
        for(U j=1;j<i;j++) if(nodes[j].live)
            candidates.emplace(joint(nodes[j],node)-nodes[j].cost-node.cost,j,i);
    }
    void assign(U i,U depth,U code,Code& result) const{
        if(i<256) {result[i]=Byte(code);return;}
        assign(nodes[i].zero,depth+1,code,result);
        assign(nodes[i].one,depth+1,depth<8?code|(1u<<depth):code,result);
    }
    Code train(Mode mode,U seed){
        Code result{};
        U root=0,next=256;
        for(U i=1;i<256;i++) if(nodes[i].freq) {
            nodes[i].cost=joint(nodes[i],nodes[0]);
            insert(i);root=i;
        }
        if(!root) throw std::runtime_error("empty training input");
        while(!candidates.empty()){
            auto [delta,i,j]=candidates.top();
            candidates.pop();
            auto& a=nodes[i];auto& b=nodes[j];
            if(!a.live || !b.live) continue;
            a.live=b.live=false;
            auto& c=nodes[next];
            c.freq=a.freq+b.freq;
            c.left=a.left+b.left;c.right=a.right+b.right;
            c.cost=a.cost+b.cost+delta;
            c.zero=a.freq>=b.freq?i:j;
            c.one=a.freq>=b.freq?j:i;
            for(U k=0;k<512;k++) c.counts[k]=a.counts[k]+b.counts[k];
            root=next++;
            insert(root);
        }
        assign(root,0,0,result);
        if(mode==SHUFFLE){
            std::array<std::vector<U>,32> groups;
            for(U i=1;i<256;i++) if(nodes[i].freq)
                groups[31-__builtin_clz(nodes[i].freq)].push_back(i);
            U x=seed^0xB139C57Du;
            for(auto& g:groups) for(U n=g.size();n>1;n--){
                x^=x<<13;x^=x>>17;x^=x<<5;
                std::swap(result[g[n-1]],result[g[x%n]]);
            }
        }
        return result;
    }
};
}
