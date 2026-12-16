// Development-only measurement. An unlimited dictionary and real-valued
// byte-level mixture are for opportunity analysis, not model inference.
#include "model.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string_view>
#include <unordered_map>
using namespace a08;
struct Band {
    Big total=0,hits=0;
    double bits=0,delta=0;
};

int main(int argc,char** argv){
    if(argc!=3) return 2;
    auto local=Model::load(argv[1]);
    Band table[5][6]{};
    U lengths[]={3,4,6,8,12};
    Big nbytes=0;
    double loss=0;
    auto start=ns();
    docs(bytes(argv[2]),[&](const Byte* p,U n){
        std::unordered_map<std::string_view,U> index;
        Big h=0;
        for(U i=0;i<n;i++){
            U x=p[i],prefix=1;
            double prob=1;
            for(U k=8;k;k--){
                U y=(x>>(k-1))&1,q=local.prob(h,prefix);
                prob*=double(y?q:scale-q)/scale;
                prefix=(prefix<<1)|y;
            }
            loss-=std::log2(prob);
            for(U j=0;j<5;j++){
                U width=lengths[j];
                if(i<width) continue;
                std::string_view key(reinterpret_cast<const char*>(p+i-width),width);
                auto [it,fresh]=index.emplace(key,i);
                if(fresh) continue;
                U d=i-it->second;
                U g=d<=32?0:d<=128?1:d<=512?2:d<=2048?3:d<=8192?4:5;
                bool hit=p[it->second]==x;
                it->second=i;
                auto& t=table[j][g];
                ++t.total;t.hits+=hit;t.bits-=std::log2(prob);
                t.delta+=std::log2((.75*prob+(hit?.25:0.))/prob);
            }
            h=(h<<8)|x;
        }
        nbytes+=n;
    });
    std::cout<<std::setprecision(17)<<nbytes<<' '<<loss<<' '<<ns()-start<<'\n';
    for(U j=0;j<5;j++) for(U g=0;g<6;g++){
        auto& t=table[j][g];
        std::cout<<lengths[j]<<' '<<g<<' '<<t.total<<' '<<t.hits<<' '<<t.bits<<' '<<t.delta<<'\n';
    }
}
