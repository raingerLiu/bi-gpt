#pragma once
#include "span.hpp"

namespace a13 {
enum Arm : U { BASE,BRIDGE,SPAN,STRUCTURE,MAXGAIN,STEP,NARMS };
inline bool eligible(const Candidate& c){return c.distance && c.inner>=12;}
inline bool begin(Plan& p,Arm mode,const Decision& d) {
    if(mode<SPAN || p.active() || !d.count || d.salience<32) return false;
    const auto& c=(mode==MAXGAIN)?d.best():d.options[0];
    if(!eligible(c) || (mode!=STRUCTURE && c.gain<unit)) return false;
    p.commit(c);
    if(mode==STRUCTURE) p.left=horizon_bytes;
    if(mode==STEP) p.left=1;
    return true;
}
inline bool prepare(const Model13& m,State& s,Hint h,Plan& p,Arm mode) {
    if(mode<SPAN || p.active()) return false;
    if(mode==MAXGAIN) return begin(p,mode,decide(m,s,h));
    auto d=proposals(s,m.w,h);
    if(d.count && d.salience>=32 && eligible(d.options[0]) && mode!=STRUCTURE)
        trial(m,s,d.options[0]);
    return begin(p,mode,d);
}
inline U nudge(U x,U p,U lane,U q) {
    if((x>>(8-lane))!=p) return q;
    U b=(x>>(7-lane))&1;
    U v=adjust(q,b,10);
    return !b && v==32768?32767:v;
}
inline U proposed(const State& s,const Plan& p) {
    return p.left?256+s.mem.previous(p.distance):0;
}
// Conservatively include both the transient candidate list and undo log.
constexpr U deployment=512*1024+sizeof(Gate)+sizeof(Weights)+sizeof(State)+sizeof(Decision)
                     +sizeof(Journal)+sizeof(Plan)+sizeof(Readout)+sizeof(Hint)+sizeof(Proposal)+sizeof(Anchor);
static_assert(deployment<=644*1024);
}
