#include "policy.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a13;
struct Part {U count=0;double bits[NARMS]{};};
struct Use {U starts=0,active=0,hits=0,bytes=0;};
static double loss[scale];

int main(int argc,char** argv){
    if(argc!=6) return 2;
    const auto m=Model13::load(argv[1],argv[2],argv[3]);
    std::vector<Big> seen;
    seen.reserve(9*M);
    docs(bytes(argv[4]),[&](const Byte* p,U n){
        Big h=0;
        for(U i=0;i<n;i++){
            if(i>=7) seen.push_back(h&mask);
            h=(h<<8)|p[i];
        }
    });
    std::sort(seen.begin(),seen.end());
    seen.erase(std::unique(seen.begin(),seen.end()),seen.end());
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17)<<deployment<<' '<<sizeof(Journal)<<' '<<sizeof(Decision)<<'\n';
    docs(bytes(argv[5]),[&](const Byte* p,U n){
        State state;
        Part parts[3]{};
        Use usage[NARMS]{};
        Plan plans[NARMS]{};
        U opportunities=0,trials=0,can_read=0;
        double active_gain=0,hit_gain=0;
        for(U i=0;i<n;i++){
            Big h=state.mem.h;
            U group=i<7?2:std::binary_search(seen.begin(),seen.end(),h&mask);
            auto& part=parts[group];
            ++part.count;
            auto hint=state.mem.read();
            auto bridge=state.choose(m.w,state.anchor());
            auto decision=decide(m,state,hint);
            opportunities+=decision.count>0;
            trials+=decision.count;
            bool trigger=decision.count && decision.salience>=32 && eligible(decision.options[0]);
            can_read+=!plans[SPAN].active() && trigger;
            U picks[NARMS]{};
            for(U j=SPAN;j<NARMS;j++){
                auto& stats=usage[j];
                if(begin(plans[j],Arm(j),decision)){
                    ++stats.starts;
                    stats.bytes+=plans[j].left;
                }
                picks[j]=proposed(state,plans[j]);
                stats.active+=picks[j]!=0;
                stats.hits+=picks[j]==256u+p[i];
            }
            U prefix=1;
            Readout r(hint);
            double gain=0;
            for(U k=0;k<8;k++){
                U y=(p[i]>>(7-k))&1,q=m.tree.prob(h,prefix);
                U base=r.predict(m.gate,prefix,k,q);
                auto cost=[&](U v){return loss[y?v:scale-v];};
                part.bits[BASE]+=cost(base);
                part.bits[BRIDGE]+=cost(bridge.predict(m.w,prefix,k,base,r.surprise));
                for(U j=SPAN;j<NARMS;j++) {
                    double adjusted=cost(nudge(picks[j],prefix,k,base));
                    part.bits[j]+=adjusted;
                    if(j==SPAN) gain+=cost(base)-adjusted;
                }
                r.accept(y,q);
                prefix=(prefix<<1)|y;
            }
            active_gain+=gain;
            if(picks[SPAN]==256u+p[i]) hit_gain+=gain;
            for(U j=SPAN;j<NARMS;j++) plans[j].accept(p[i],Byte(picks[j]));
            state.push(m.w,hint,p[i]);
        }
        for(auto& a:parts){
            std::cout<<a.count<<' ';
            for(auto x:a.bits) std::cout<<x<<' ';
        }
        for(U j=SPAN;j<NARMS;j++){
            const auto& a=usage[j];
            std::cout<<a.starts<<' '<<a.active<<' '<<a.hits<<' '<<a.bytes<<' ';
        }
        std::cout<<opportunities<<' '<<trials<<' '<<can_read<<' '<<active_gain<<' '<<hit_gain<<'\n';
    });
}
