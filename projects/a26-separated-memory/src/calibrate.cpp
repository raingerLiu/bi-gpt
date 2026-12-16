#include "separate.hpp"
#include "tree.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a11;
using a06::tree_detail::unit;
struct Bin {
    Big costs[16]{};
    Byte pick(U parent=16)const{
        U i=std::min_element(costs,costs+16)-costs;
        if(parent<16 && costs[parent]<=costs[i]+8*unit)return Byte(parent);
        return Byte(i);
    }
};
static Gate choose(const std::vector<Bin>& raw){
    std::vector<Byte> parent={16};
    for(U n:{1u,8u,40u,320u,1280u,3840u,cells}){
        std::vector<Byte> next;
        for(U i=0;i<n;i++){
            Bin bin;
            for(U j=i*(cells/n);j<(i+1)*(cells/n);j++)
                for(U k=0;k<16;k++)bin.costs[k]+=raw[j].costs[k];
            next.push_back(bin.pick(parent[i/(n/parent.size())]));
        }
        parent.swap(next);
    }
    Gate gate;
    std::copy(parent.begin(),parent.end(),gate.action.begin());
    return gate;
}
template<bool many>
void fit(const Model& tree,const std::vector<Byte>& buf,const char* output){
    std::vector<U> costs(scale);
    for(U i=1;i<scale;i++)costs[i]=a06::tree_detail::log_cost(i);
    std::vector<Bin> bins[3];
    for(auto& v:bins)v.resize(cells);
    U events[3]{},total=0;
    docs(buf,[&](const Byte* p,U n){
        MultiMemory mem;
        for(U i=0;i<n;i++){
            auto h=mem.read();
            Separated<many> r(h);
            U prefix=1;
            for(U k=0;k<8 && r.applies(prefix,k);k++){
                U y=(p[i]>>(7-k))&1,q=tree.prob(mem.h,prefix);
                Bin& bin=bins[r.group][r.address(k,q)];
                for(U a=0;a<16;a++){
                    U v=adjust(q,r.bit(k),a);
                    bin.costs[a]+=costs[y?v:scale-v];
                }
                ++events[r.group];
                prefix=(prefix<<1)|y;
                r.accept(y,q);
            }
            mem.push(p[i]);
        }
        total+=n;
    });
    if(total!=M)throw std::runtime_error("calibration length");
    SplitGate g;
    for(U i=0;i<3;i++){g.group[i]=choose(bins[i]);std::cout<<events[i]<<' ';}
    g.save(output);
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    auto t=ns();
    auto tree=Model::load(argv[1]);
    auto data=bytes(argv[2]);
    if(std::string(argv[3])=="many")fit<true>(tree,data,argv[4]);
    else fit<false>(tree,data,argv[4]);
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r))return 3;
    std::cout<<ns()-t<<' '<<r.ru_maxrss<<' '<<sizeof(Separated<true>)<<' '<<sizeof(MultiHint)<<'\n';
}
