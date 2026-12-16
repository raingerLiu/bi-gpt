#pragma once
#include "memory.hpp"

namespace a11 {
struct Entry { uint16_t distance; Byte length,value; };
struct MultiHint : Hint {
    Entry list[8]{};
    U size=0;
    bool conflict()const{
        for(U j=1;j<size;j++)if(list[j].value!=list[0].value)return true;
        return false;
    }
};

struct MultiMemory : Memory {
    MultiHint read(U window=horizon,bool reverse=false)const{
        MultiHint out;
        if(pos<4)return out;
        U entry=head[slot()];
        for(U t=0;entry && t<8;++t){
            U idx=entry-1,d=pos-idx;
            if(d+3>window)break;
            U limit=std::min({32u,idx,window-d});
            U n=0;
            while(n<limit && previous(1+n)==previous(d+1+n))++n;
            if(n>=3){
                Byte v=previous(reverse?std::min(pos,window)+1-d:d);
                out.list[out.size++]={uint16_t(d),Byte(n),v};
                if(n>out.length)static_cast<Hint&>(out)=Hint{d,n,0,v};
                else if(n==out.length){
                    if(out.value!=v)out.consensus=2;
                    else if(!out.consensus)out.consensus=1;
                }
            }
            entry=link[idx&(horizon-1)];
        }
        return out;
    }
};
static_assert(sizeof(MultiMemory)==sizeof(Memory));

struct MultiReadout : Readout {
    const MultiHint& candidates;
    explicit MultiReadout(const MultiHint& h):Readout(h),candidates(h){}
    MultiReadout(MultiHint&&)=delete;
    bool applies(U p,U k){
        if(candidates.size<=1)return Readout::applies(p,k);
        U count=0,ones=0;
        Hint best{};
        for(U i=0;i<candidates.size;i++){
            auto a=candidates.list[i];
            if(a.length<best.length || ((256u+a.value)>>(8-k))!=p)continue;
            if(a.length>best.length){
                best={a.distance,a.length,0,a.value};
                count=ones=0;
            }
            ++count;
            ones+=(a.value>>(7-k))&1;
        }
        if(!count)return false;
        U b=ones+ones==count?((best.value>>(7-k))&1):U(ones+ones>count);
        value=b<<(7-k);
        U l=best.level();
        base=(l<<2)+l+best.age();
        vote=count==1?0:ones==count || !ones?1:2;
        return true;
    }
    U predict(const Gate& gate,U p,U k,U q){
        return applies(p,k)?adjust(q,bit(k),gate.action[address(k,q)]):q;
    }
};
}
