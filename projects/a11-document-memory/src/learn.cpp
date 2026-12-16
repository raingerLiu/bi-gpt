#include "memory.hpp"
#include "tree.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a11;
using a06::tree_detail::unit;

struct Costs {
    Big loss[16]{};
    void add(const Costs& c){
        for(U s=0;s<16;s++) loss[s]+=c.loss[s];
    }
    U pick(U parent=16) const {
        U k=std::min_element(loss,loss+16)-loss;
        if(parent<16 && loss[k]+8*unit>=loss[parent]) return parent;
        return k;
    }
};

int main(int argc,char** argv){
    if(argc!=4) return 2;
    Big start=ns();
    auto m=Model::load(argv[1]);
    auto stream=bytes(argv[2]);
    Big read=ns();
    std::vector<U> cost(scale);
    for(U i=1;i<scale;i++) cost[i]=a06::tree_detail::log_cost(i);
    const U sizes[]={1,8,40,320,1280,3840,cells};
    std::vector<std::vector<Costs>> counts;
    for(auto n:sizes) counts.emplace_back(n);
    U total=0,matched=0,events=0;
    docs(stream,[&](const Byte* p,U n){
        Memory mem;
        total+=n;
        for(U i=0;i<n;i++){
            auto hint=mem.read();
            if(hint.length){
                ++matched;
                Readout r(hint);
                U prefix=1;
                for(U k=0;k<8 && r.applies(prefix,k);k++){
                    U y=(p[i]>>(7-k))&1,q=m.prob(mem.h,prefix);
                    auto& bin=counts.back()[r.address(k,q)];
                    for(U a=0;a<16;a++){
                        U v=adjust(q,r.bit(k),a);
                        bin.loss[a]+=cost[y?v:scale-v];
                    }
                    ++events;
                    prefix=(prefix<<1)|y;
                    r.accept(y,q);
                }
            }
            mem.push(p[i]);
        }
    });
    if(total!=M) return 3;
    for(U d=6;d;d--){
        U stride=sizes[d]/sizes[d-1];
        for(U i=0;i<sizes[d];i++) counts[d-1][i/stride].add(counts[d][i]);
    }
    U fixed=counts[0][0].pick();
    std::vector<Byte> prev(1,Byte(fixed));
    U changes[6]{};
    for(U d=1;d<=6;d++){
        std::vector<Byte> next(sizes[d]);
        U stride=sizes[d]/sizes[d-1];
        for(U i=0;i<sizes[d];i++){
            U a=prev[i/stride];
            next[i]=counts[d][i].pick(a);
            changes[d-1]+=next[i]!=a;
        }
        prev.swap(next);
    }
    Gate g;
    std::copy(prev.begin(),prev.end(),g.action.begin());
    Big trained=ns();
    g.save(argv[3]);
    auto saved=ns();
    rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)) return 4;
    std::cout<<read-start<<' '<<trained-read<<' '<<saved-trained<<' '<<usage.ru_maxrss<<' '
             <<matched<<' '<<events<<' '<<fixed<<' '<<sizeof(Memory)<<' '<<sizeof(Readout);
    for(auto x:changes) std::cout<<' '<<x;
    for(auto x:counts[0][0].loss) std::cout<<' '<<x;
    std::cout<<'\n';
}
