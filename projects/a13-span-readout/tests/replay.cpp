// Read-only A13 audit: tree gate bridge documents -> per-document numbers.
// Columns: bytes base_bits span_bits starts active hits. No other policy arms.
#include "../src/policy.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
using namespace a13;
using Loss = std::array<double,65536>;

void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Audit {
    Memory base;
    State span;
    Plan plan;
    uint64_t starts=0,active=0,hits=0;
    long double base_bits=0,span_bits=0;

    void observe(const Model13& m, Byte byte, const Loss& loss) {
        const Hint ref=base.read(), hint=span.mem.read();
        require(base.h==span.mem.h && base.pos==span.mem.pos &&
                ref.length==hint.length && ref.distance==hint.distance &&
                ref.value==hint.value && ref.consensus==hint.consensus,"A11 history diverged");
        // The selector sees only the SPAN arm's state before the target byte.
        const bool started=prepare(m,span,hint,plan,SPAN);
        starts+=started;
        const bool on=plan.active();
        require(!started || on,"empty plan");
        if (on) {
            require(plan.left<=12 && plan.distance>=33 && plan.distance<=base.pos,
                    "invalid intervention");
            ++active;
        }
        const Byte candidate=on?base.previous(plan.distance):0;
        hits+=on && candidate==byte;
        Readout reference(ref);
        bool matches=on;
        for (U i=0;i<8;++i) {
            const U shift=7-i;
            const U prefix=(256+U(byte))>>(shift+1);
            const U q=m.tree.prob(base.h,prefix);
            const U p=reference.predict(m.gate,prefix,i,q);
            const U y=(byte>>shift)&1;
            const U wanted=(candidate>>shift)&1;
            // Independent action 10, including the zero-bit tie rule.
            U pspan=p;
            if(matches)
                pspan=wanted ? (65536+p)/2 : std::min(32767u,(p+1)/2);
            require(pspan && pspan<65536 && p && p<65536,"invalid probability");
            base_bits+=loss[y?p:65536-p];
            span_bits+=loss[y?pspan:65536-pspan];
            matches=matches && wanted==y;
            reference.accept(y,q);
        }
        if (on) {
            if (!matches) plan.left=0;
            else --plan.left;
        }
        base.push(byte);
        span.push(m.w,hint,byte);
    }
};
} // namespace

int main(int argc,char** argv) try {
    if (argc!=5) throw std::runtime_error("expected tree gate bridge eval");
    const Model13 model=Model13::load(argv[1],argv[2],argv[3]);
    std::ifstream input(argv[4],std::ios::binary);
    require(bool(input),"cannot open input");
    Loss losses{};
    for(U n=1;n<losses.size();++n) losses[n]=-std::log2(double(n)/65536);
    std::cout<<std::setprecision(18);
    size_t docs=0;
    while (input.peek()!=EOF) {
        Audit audit{};
        while (input.peek()>0) audit.observe(model,Byte(input.get()),losses);
        require(audit.base.pos!=0,"empty document");
        for (int k=0;k<8;++k) require(input.get()==0,"bad separator");
        require(audit.hits<=audit.active && audit.active<=audit.starts*12 &&
                audit.starts<=audit.active && audit.active<=audit.base.pos,"accounting");
        std::cout<<audit.base.pos<<' '<<audit.base_bits<<' '<<audit.span_bits<<' '
                 <<audit.starts<<' '<<audit.active<<' '<<audit.hits<<'\n';
        ++docs;
    }
    require(docs && !input.bad() && bool(std::cout),"I/O failure");
    return 0;
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 2;
}
