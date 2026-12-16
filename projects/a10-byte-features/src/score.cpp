// The training suffix index labels positions for analysis only. No prediction
// depends on its contents, including the current token or any future tokens.
#include "predict.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a10;

struct Suffixes {
    std::vector<Big> keys;
    explicit Suffixes(const std::string& path) {
        keys.reserve(9*M);
        docs(bytes(path),[&](const Byte* p,U n){
            Big h=0;
            for(U i=0;i<n;i++){
                keys.push_back(__builtin_bswap64(h));
                h=((h<<8)|p[i])&mask;
            }
        });
        if(keys.size()!=9*M) throw std::runtime_error("training count");
        std::sort(keys.begin(),keys.end());
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    }
    U group(Big h) const {
        Big key=__builtin_bswap64(h&mask);
        auto it=std::lower_bound(keys.begin(),keys.end(),key);
        U best=0;
        auto visit=[&](Big x){
            Big diff=key^x;
            best=std::max(best,diff?U(__builtin_clzll(diff)/8):7u);
        };
        if(it!=keys.end()) visit(*it);
        if(it!=keys.begin()) visit(*(it-1));
        return best<3?0:best<5?1:best<7?2:3;
    }
};

static double loss[scale];
constexpr U bins=5;
struct Structure {
    Big reads[128]{},ops[128]{},depths[2][25]{};
    void walk(const Extended& e,U i,U depth){
        if(depth>24) throw std::runtime_error("depth");
        U x=e.m.tree[i];
        if(!(x>>31)) return;
        U op=(x>>24)&127;
        ++ops[op];++depths[op>>6][depth];
        walk(e,x&history,depth+1);
        walk(e,(x&history)+1,depth+1);
    }
};

int main(int argc,char** argv){
    if(argc<4) return 2;
    auto eval=bytes(argv[2]);
    std::vector<Byte> labels;
    {
        const Suffixes index(argv[1]);
        docs(eval,[&](const Byte* p,U n){
            Big h=0;
            U counts[bins]{};
            for(U i=0;i<n;i++){
                U g=i>=7?index.group(h):4;
                labels.push_back(g);
                ++counts[g];
                h=(h<<8)|p[i];
            }
            for(auto c:counts) std::cout<<c<<' ';
            std::cout<<'\n';
        });
    }
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    for(int j=3;j<argc;j++){
        auto e=Extended::load(argv[j]);
        U pos=0;
        Structure stats;
        for(U r=1;r<256;r++) stats.walk(e,r,0);
        docs(eval,[&](const Byte* p,U n){
            State state;
            double bits[bins]{};
            for(U i=0;i<n;i++){
                U x=p[i],r=1,g=labels[pos++];
                for(U k=8;k;k--){
                    U q=e.predict<true>(state,r,stats.reads);
                    U y=(x>>(k-1))&1;
                    bits[g]+=loss[y?q:scale-q];
                    r=(r<<1)|y;
                }
                state.push(x,e.code);
            }
            for(double v:bits) std::cout<<v<<' ';
            std::cout<<'\n';
        });
        if(pos!=labels.size()) return 3;
        for(auto v:stats.reads) std::cout<<v<<' ';
        std::cout<<'\n';
        for(auto v:stats.ops) std::cout<<v<<' ';
        std::cout<<'\n';
        for(auto& d:stats.depths){
            for(auto v:d) std::cout<<v<<' ';
            std::cout<<'\n';
        }
    }
}
