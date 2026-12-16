// Evaluate the entire next-byte decision tree, including off-path prefixes.
#include "repeat.hpp"
#include <iostream>
using namespace a16;
struct Decision {
    U q[256]{};
    void visit(const Model& m,const Gate& gate,const Table& table,Big h,Readout r,Proposal a,U prefix=1,U k=0){
        if(k==8) return;
        U raw=m.prob(h,prefix);
        U base=r.predict(gate,prefix,k,raw);
        q[prefix]=table.predict(a,prefix,k,base,r.surprise);
        for(U b=0;b<2;b++){
            Readout next=r;
            next.accept(b,raw);
            visit(m,gate,table,h,next,a,2*prefix+b,k+1);
        }
    }
};
int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto m=Model::load(argv[1]);
    auto gate=Gate::load(argv[2]);
    Table table;
    table.load(argv[3]);
    docs(bytes(argv[4]),[&](const Byte* p,U n){
        Memory mem;
        for(U i=0;i<n;i++){
            if(i+16>=n){
                bool skip=repeated(mem);
                auto hint=skip?Hint{}:mem.read();
                auto a=skip?Proposal{}:table.lookup(mem,hint,11);
                Decision v;
                v.visit(m,gate,table,mem.h,Readout(hint),a);
                v.q[0]=!!hint.length+2*a.present();
                std::cout.write((char*)v.q,sizeof(v.q));
            }
            mem.push(p[i]);
        }
    });
}
