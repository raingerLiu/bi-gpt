#include "gate.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a09;

static double loss[scale];
constexpr U arms=9,bands=5;
struct Bin {
    U n=0;
    double bits[arms]{};
    U usage[actions]{};
};

// Test-only history labels. No trained tree or gate has access to this index.
struct Suffixes {
    std::vector<Big> keys;
    explicit Suffixes(const std::string& file) {
        docs(bytes(file),[&](const Byte* p,U n){
            Big h=0;
            for(U i=0;i<n;i++){
                keys.push_back(__builtin_bswap64(h));
                h=((h<<8)|p[i])&mask;
            }
        });
        std::sort(keys.begin(),keys.end());
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    }
    U longest(Big key) const {
        auto it=std::lower_bound(keys.begin(),keys.end(),key);
        U len=0;
        auto update=[&](Big x){
            Big diff=x^key;
            len=std::max(len,diff?U(__builtin_clzll(diff)>>3):7u);
        };
        if(it!=keys.end()) update(*it);
        if(it!=keys.begin()) update(*(it-1));
        return len;
    }
};
U bucket_length(U len){return len<3?0:len<5?1:len<7?2:3;}

int main(int argc,char** argv){
    if(argc!=4) return 2;
    std::string s=argv[1];
    auto m=Pair::load(s+".n.128",s);
    auto single=Model::load(s+".w.644"), full=Model::load(s+".full.644"),wide=Model::load(s+".w.512");
    if(wide.tree.size()!=m.wide.tree.size()) return 3;
    for(U i=0;i<wide.tree.size();i++){
        U v=m.wide.tree[i];
        if((v>>31?v:Q(v))!=wide.tree[i]) return 4;
    }
    U fixed=std::stoul(argv[2]);
    auto first=bytes(s+".first"),second=bytes(s+".second");
    if(first.size()!=128 || second.size()!=1024 || fixed>=actions) return 5;
    const Suffixes training(s+".base"),cal(s+".cal");
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    docs(bytes(argv[3]),[&](const Byte* p,U n){
        Bin bins[2*bands]{};
        Big h=0;
        for(U i=0;i<n;i++){
            U a=4,b=4;
            if(i>=7) {
                Big key=__builtin_bswap64(h);
                U l=training.longest(key);
                a=bucket_length(l);
                b=l==7?a:bucket_length(std::max(l,cal.longest(key)));
            }
            auto& x=bins[a];
            auto& z=bins[b+bands];
            ++x.n;++z.n;
            Signal signal;
            U prefix=1;
            for(U j=8;j;j--){
                U y=(p[i]>>(j-1))&1;
                U q=m.near.prob(h,prefix),leaf=m.wide.prob(h,prefix),w=Q(leaf);
                U addr=signal.address(w,q,leaf>>16);
                U act=m.gate[addr];
                x.usage[act]++;z.usage[act]++;
                U probs[arms]={q,w,mix(w,q,6),mix(w,q,fixed),mix(w,q,first[addr>>5]),
                               mix(w,q,second[addr>>2]),mix(w,q,act),single.prob(h,prefix),full.prob(h,prefix)};
                for(U k=0;k<arms;k++){
                    double v=loss[y?probs[k]:scale-probs[k]];
                    x.bits[k]+=v;z.bits[k]+=v;
                }
                signal.accept(w,q,y);
                prefix=(prefix<<1)|y;
            }
            h=((h<<8)|p[i])&mask;
        }
        for(auto& bin:bins){
            std::cout<<bin.n<<' ';
            for(auto v:bin.bits) std::cout<<v<<' ';
            for(auto v:bin.usage) std::cout<<v<<' ';
        }
        std::cout<<'\n';
    });
}
