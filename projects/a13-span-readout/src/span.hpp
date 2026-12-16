#pragma once
#include "bridge.hpp"

namespace a13 {
using namespace a12;
constexpr U horizon_bytes=12;
constexpr int unit=128;

// Lower-resolution integer loss for generation. Normalize q to [32768,65536)
// and linearly interpolate between successive powers of two in Q7.
inline int cost(U q){
    int bits=0;
    if(q<256) {q<<=8;bits+=8;}
    if(q<4096) {q<<=4;bits+=4;}
    if(q<16384) {q<<=2;bits+=2;}
    if(q<32768) {q<<=1;++bits;}
    return (bits<<7)+int((65536-q)>>8);
}

struct Model13 {
    Model tree;
    Gate gate;
    Weights w;
    static Model13 load(const char* tree,const char* gate,const char* weights){
        return {Model::load(tree),Gate::load(gate),Weights::load(weights)};
    }
};

// Restore modifications in reverse order, including when two speculative
// pushes hit the same bucket. The position and history are saved only once.
struct Journal {
    struct Change {U bucket,head,link; Fork fork; Byte overwritten;};
    Change undo[horizon_bytes];
    Big h;
    U pos;
    explicit Journal(const State& s):h(s.mem.h),pos(s.mem.pos){}
    void push(State& s,const Weights& w,Hint hint,Byte x){
        auto& m=s.mem;
        U t=m.pos,b=m.slot();
        undo[t-pos]={b,m.head[b],m.link[t&8191],s.recent[t&31],m.ring[t&16383]};
        s.push(w,hint,x);
    }
    void restore(State& s) const{
        auto& m=s.mem;
        while(m.pos>pos){
            U t=--m.pos;
            const auto& v=undo[t-pos];
            m.head[v.bucket]=v.head;m.link[t&8191]=v.link;
            s.recent[t&31]=v.fork;m.ring[t&16383]=v.overwritten;
        }
        m.h=h;
    }
};

struct Candidate {
    U distance=0,right=0,inner=0,order=0;
    int gain=0;
    U length=0;
};
struct Decision {
    Candidate options[3]{};
    U count=0,chosen=0,salience=0;
    int margin=0;
    const Candidate& best() const {return options[chosen];}
};
struct Plan {
    U distance=0,left=0;
    bool active() const{return left!=0;}
    void commit(const Candidate& c){distance=c.distance;left=c.length;}
    void accept(Byte x,Byte proposed){
        if(left) left=x==proposed?left-1:0;
    }
};

// A second matching block can identify a field even when words between it
// and the continuation differ. Both pieces are bounded by the chosen fork.
inline U inside(const Memory& m,U d,U offset,U gap){
    U best=0;
    for(U skip=0;skip<=std::min(6u,offset);skip++){
        U limit=std::min(8u,offset-skip);
        for(U k=0;k+3<=gap;k++){
            U n=0;
            while(n<limit && n+k<gap && m.previous(1+d+skip+n)==m.previous(1+k+n)) ++n;
            if(n>=3) best=std::max(best,(n<<2)-skip);
        }
    }
    return best;
}

inline Decision proposals(const State& state,const Weights& w,Hint hint){
    Decision out;
    Anchor a=state.anchor();
    out.salience=a.fork.salience;
    if(a.fork.len<5 || a.fork.salience<28 || hint.length>=10) return out;
    for(U i=1;i<=a.limit();i++){
        auto p=state.propose(w,a,i);
        if(!p.right) continue;
        U d=a.start()-i;
        U inner=inside(state.mem,d,i,a.gap);
        U gap=i>a.gap?i-a.gap:a.gap-i;
        U priority=((inner+(p.right<<2)+w.rarity[p.value])<<6)+(40-gap);
        Candidate c{d,p.right,inner,priority};
        for(auto& v:out.options) if(c.order>v.order) std::swap(c,v);
        if(out.count<3) ++out.count;
    }
    return out;
}

inline void trial(const Model13& model,State& s,Candidate& c) {
    Journal undo(s);
    int net=0;
    for(U i=0;i<horizon_bytes;i++){
        // The source is at least 33 bytes back; the whole span existed
        // before the trial. Pointer advances with the speculative position.
        Byte x=s.mem.previous(c.distance);
        auto hint=s.mem.read();
        Readout r(hint);
        auto alt=s.choose(model.w,s.anchor());
        U p=1;
        for(U k=0;k<8;k++){
            U y=(x>>(7-k))&1,q=model.tree.prob(s.mem.h,p);
            U base=r.predict(model.gate,p,k,q);
            U next=alt.predict(model.w,p,k,base,r.surprise);
            net+=cost(y?base:scale-base)-cost(y?next:scale-next);
            r.accept(y,q);
            p=(p<<1)|y;
        }
        net-=unit/4;
        if(net>c.gain) {c.gain=net;c.length=i+1;}
        if(net+2*unit<c.gain) break;
        undo.push(s,model.w,hint,x);
    }
    undo.restore(s);
}

inline Decision decide(const Model13& model,State& state,Hint hint){
    auto out=proposals(state,model.w,hint);
    int high=-1,second=0;
    for(U i=0;i<out.count;i++){
        auto& c=out.options[i];
        trial(model,state,c);
        if(c.gain>high) {
            second=std::max(high,0);high=c.gain;out.chosen=i;
        } else second=std::max(second,c.gain);
    }
    if(out.count) out.margin=high-second;
    return out;
}
}
