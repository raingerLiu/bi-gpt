#pragma once
#include "multi.hpp"
namespace a11 {
struct SplitGate {
    Gate group[3];
    void save(const std::string& path)const{
        std::ofstream out(path,std::ios::binary);
        out.write((const char*)group,sizeof(group));
        out.close();
        if(!out)throw std::runtime_error("save gates");
    }
    static SplitGate load(const std::string& path){
        auto v=bytes(path);
        if(v.size()!=3*cells || *std::max_element(v.begin(),v.end())>15)throw std::runtime_error("gate format");
        SplitGate g;
        for(U i=0;i<3;i++)std::copy_n(v.data()+i*cells,cells,g.group[i].action.data());
        return g;
    }
};
static_assert(sizeof(SplitGate)==3*cells);
template<bool many>
struct Separated : MultiReadout {
    U group=0;
    bool conflict;
    explicit Separated(const MultiHint& h):MultiReadout(h),conflict(h.conflict()){}
    Separated(MultiHint&&)=delete;
    bool applies(U p,U k){
        if(!conflict)return Readout::applies(p,k);
        if constexpr(many){
            group=((256+candidates.value)>>(8-k))==p?1:2;
            return MultiReadout::applies(p,k);
        }
        group=candidates.consensus==2?2:1;
        return Readout::applies(p,k);
    }
    U predict(const SplitGate& weights,U p,U k,U q){
        if(!applies(p,k))return q;
        return adjust(q,bit(k),weights.group[group].action[address(k,q)]);
    }
};
}
