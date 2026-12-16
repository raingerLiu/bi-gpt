// Evaluation-only labels. Index the distinct 7-byte histories from one
// evaluation group, then join all three nested training streams to that set.
#include "model.hpp"
#include <iostream>
using namespace a08;
struct Seen {
    std::vector<Big> keys;
    std::vector<Byte> first;
    explicit Seen(U n){
        U size=1;
        while(size<2*n) size<<=1;
        keys.resize(size);
        first.resize(size);
    }
    U find(Big key) const {
        Big x=key;
        x^=x>>29;
        x*=0x9e3779b97f4a7c15ULL;
        x^=x>>32;
        U i=x&(keys.size()-1);
        while(keys[i] && keys[i]!=key) i=(i+1)&(keys.size()-1);
        return i;
    }
    void observe(const std::vector<Byte>& v,U stage){
        docs(v,[&](const Byte* p,U n){
            Big h=0;
            for(U i=0;i<n;i++){
                if(i>=7){
                    U j=find(h);
                    if(!stage) keys[j]=h;
                    else if(keys[j] && !first[j]) first[j]=stage;
                }
                h=((h<<8)|p[i])&mask;
            }
        });
    }
};

int main(int argc,char** argv){
    if(argc!=6) return 2;
    auto data=bytes(argv[1]);
    Seen seen(data.size());
    seen.observe(data,0);
    for(U j=1;j<=3;j++) seen.observe(bytes(argv[j+1]),j);
    std::ofstream f(argv[5],std::ios::binary);
    docs(data,[&](const Byte* p,U n){
        Big h=0;
        for(U i=0;i<n;i++){
            Byte bin=4;
            if(i>=7) bin=seen.first[seen.find(h)];
            f.put(char(bin));
            h=((h<<8)|p[i])&mask;
        }
    });
    f.close();
    return f?0:3;
}
