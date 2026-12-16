// Post-hoc diagnostic. Count only histories that preceded training targets.
// An exact reversed suffix of length k is a common prefix of two ordered keys.
#include "../src/model.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
using namespace a08;
static double loss[scale];
struct Bin {
    Big count=0;
    double near=0,wide=0;
};

U longest(const std::vector<Big>& keys,Big key) {
    auto it=std::lower_bound(keys.begin(),keys.end(),key);
    U best=0;
    auto test=[&](Big x){
        Big diff=x^key;
        best=std::max(best,diff?U(__builtin_clzll(diff)/8):7u);
    };
    if(it!=keys.end()) test(*it);
    if(it!=keys.begin()) test(*(it-1));
    return best;
}

int main(int argc,char** argv){
    if(argc!=6) return 2;
    auto near=Model::load(argv[1]),wide=Model::load(argv[2]);
    std::vector<Big> keys;
    keys.reserve(8*M);
    docs(bytes(argv[3]),[&](const Byte* p,U n){
        Big h=0;
        for(U i=0;i<n;i++){
            keys.push_back(__builtin_bswap64(h));
            h=((h<<8)|p[i])&mask;
        }
    });
    if(keys.size()!=8*M) return 3;
    std::sort(keys.begin(),keys.end());
    keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    for(int g=4;g<=5;g++){
        docs(bytes(argv[g]),[&](const Byte* p,U n){
            Big h=0;
            Bin bins[9]{};
            for(U i=0;i<n;i++){
                auto& b=bins[i<7?8:longest(keys,__builtin_bswap64(h))];
                ++b.count;
                U r=1;
                for(U j=8;j;j--){
                    U y=(p[i]>>(j-1))&1;
                    auto cost=[&](const Model& m){
                        U q=m.prob(h,r);
                        return loss[y?q:scale-q];
                    };
                    b.near+=cost(near);
                    b.wide+=cost(wide);
                    r=(r<<1)|y;
                }
                h=((h<<8)|p[i])&mask;
            }
            for(auto& b:bins) std::cout<<b.count<<' '<<b.near<<' '<<b.wide<<' ';
            std::cout<<'\n';
        });
    }
}
