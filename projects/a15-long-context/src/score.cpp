#include "long.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a15;

static double loss[scale];
struct Bin {
    U n=0,lh=0,sh=0,wh=0;
    double bits[6]{};
};
int main(int argc,char** argv){
    if(argc!=5) return 2;
    std::string base=argv[1],path=argv[2];
    auto big=Model::load(base+".8192.tree"),small=Model::load(base+".4096.tree");
    auto gb=Gate::load(base+".8192.gate"),gs=Gate::load(base+".4096.gate");
    Table table[4];
    const std::string suffix[]={".long",".short",".long.wrong",".long.null"};
    for(U j=0;j<4;j++) table[j].load(path+suffix[j]);
    if(table[2].cells!=table[3].cells || table[0].gate!=table[2].gate) return 3;
    for(U j=0;j<slots;j++) if((table[0].cells[j]^table[2].cells[j])>>8) return 4;
    auto data=bytes(argv[3]);
    U total=0;
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    docs(data,[&](const Byte* p,U n){
        Memory mem;
        Bin groups[16]{};
        for(U i=0;i<n;i++){
            auto hint=mem.read();
            Readout r(hint);
            Proposal a[4];
            for(U j=0;j<4;j++) a[j]=table[j].lookup(mem,hint,j==1?7:11);
            bool conflict=a[0].present() && a[1].present() && a[0].word!=a[1].word;
            U idx=a[0].present()+2*a[1].present()+4*bool(hint.length)+8*conflict;
            auto& bin=groups[idx];
            U x=p[i],prefix=1;
            bin.n++;
            bin.lh+=a[0].word==x+256;
            bin.sh+=a[1].word==x+256;
            bin.wh+=a[2].word==x+256;
            U surprise=0;
            for(U k=0;k<8;k++){
                U b=(x>>(7-k))&1;
                U qb=big.prob(mem.h,prefix),qs=small.prob(mem.h,prefix);
                Readout rb=r;
                rb.surprise=surprise;
                U main=rb.predict(gb,prefix,k,qb),baseq=r.predict(gs,prefix,k,qs);
                bin.bits[0]+=loss[b?main:scale-main];
                bin.bits[1]+=loss[b?baseq:scale-baseq];
                for(U j=0;j<4;j++){
                    U prob=table[j].predict(a[j],prefix,k,baseq,r.surprise);
                    bin.bits[2+j]+=loss[b?prob:scale-prob];
                }
                r.accept(b,qs);
                rb.accept(b,qb);
                surprise=rb.surprise;
                prefix=(prefix<<1)|b;
            }
            mem.push(x);
        }
        for(U i=0;i<16;i++) if(groups[i].n){
            auto& z=groups[i];
            std::cout<<i<<' '<<z.n<<' '<<z.lh<<' '<<z.sh<<' '<<z.wh;
            for(double v:z.bits) std::cout<<' '<<v;
            std::cout<<' ';
        }
        std::cout<<'\n';
        total+=n;
    });
    return total==std::stoul(argv[4])?0:5;
}
