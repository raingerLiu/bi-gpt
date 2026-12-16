#include "repeat.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
using namespace a16;
static double bits[scale];
int main(int argc,char** argv){
    if(argc!=4) return 2;
    std::string base=argv[1];
    auto tree=Model::load(base+".tree");
    auto gate=Gate::load(base+".gate");
    Table t;
    t.load(argv[2]);
    for(U i=1;i<scale;i++) bits[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    if(std::string(argv[3])=="constant"){
        for(U x=0;x<256;x++){
            Memory mem;
            for(U j=0;j<64;j++) mem.push(x);
            if(!repeated(mem)) return 4;
            U p=1;
            std::cout<<x;
            for(U k=0;k<8;k++){
                U q=tree.prob(mem.h,p),b=(x>>(7-k))&1;
                std::cout<<' '<<(b?q:scale-q);
                p=(p<<1)|b;
            }
            std::cout<<'\n';
        }
        return 0;
    }
    docs(bytes(argv[3]),[&](const Byte* p,U n){
        Memory mem;
        U runs=0,same=0;
        double orig=0,after=0,rare=0,local=0;
        for(U i=0;i<n;i++){
            bool stop=repeated(mem);
            runs+=stop;
            same+=stop && p[i]==p[i-1];
            auto hint=mem.read();
            auto a=t.lookup(mem,hint,11);
            Readout r(hint);
            U prefix=1;
            for(U k=0;k<8;k++){
                U q=tree.prob(mem.h,prefix),b=(p[i]>>(7-k))&1;
                U baseq=r.predict(gate,prefix,k,q);
                U v=t.predict(a,prefix,k,baseq,r.surprise);
                double f=bits[b?v:scale-v],g=stop?bits[b?q:scale-q]:f;
                if(stop){rare+=f;local+=g;}
                orig+=f;after+=g;
                r.accept(b,q);
                prefix=(prefix<<1)|b;
            }
            mem.push(p[i]);
        }
        std::cout<<n<<' '<<runs<<' '<<same<<' '<<orig<<' '<<after<<' '<<rare<<' '<<local<<'\n';
    });
}
