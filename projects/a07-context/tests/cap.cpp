// Isolate storage from data count. A06 uses 8 bytes per node in memory,
// A07 packs every node to 4 bytes and reserves 200 bytes after the tree.
#include "context.hpp"
#include <iostream>
#include <cmath>
#include <iomanip>
using namespace a07;

int main(int argc,char** argv){
    if(argc!=8) return 2;
    auto m=Model32::load(argv[1]);
    Big start=ns();
    std::vector<Row> rows;
    for(int i=4;i<8;i++) {
        auto r=load_train(argv[i]);
        rows.insert(rows.end(),r.begin(),r.end());
    }
    auto t=fit_tree(rows,header_bytes+8*m.tree.size(),false);
    if(t.nodes.size()!=m.tree.size()) return 3;
    Model32 out;
    for(auto& a:t.nodes) out.tree.push_back(a.child?(1u<<31)|(U(a.op)<<24)|a.child:a.payload);
    out.save(argv[2]);
    std::cout<<ns()-start<<'\n';
    auto model=Model32::load(argv[2]);
    std::ifstream f(argv[3],std::ios::binary);
    if(!f) return 4;
    std::cout<<std::setprecision(17);
    double loss[scale]{};
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    U hist=0,n=0;
    double bits=0;
    for(int x=f.get();x!=EOF;x=f.get()){
        if(!x){
            if(n) std::cout<<n<<' '<<bits<<'\n';
            hist=n=0;
            bits=0;
            continue;
        }
        U p=1;
        for(int j=7;j>=0;j--){
            U y=(x>>j)&1, q=model.local(hist,p);
            bits+=loss[y?q:scale-q];
            p=(p<<1)|y;
        }
        hist=next_hist(hist,x);
        n++;
    }
    if(f.bad() || n) return 5;
}
