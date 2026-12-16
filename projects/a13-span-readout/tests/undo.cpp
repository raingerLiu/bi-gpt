// A13 speculative rollback differential test. Runtime inputs: tree, gate, bridge.
// The oracle copies all state and takes proposed bytes from the immutable
// observed prefix. It does not invoke Journal, trial, Plan, or the Q7 helper.
#include "../src/span.hpp"
#include <cstring>
#include <iostream>
#include <random>
#include <type_traits>

namespace {
using namespace a13;
static_assert(std::is_trivially_copyable_v<State>);
static_assert(horizon_bytes == 12);
struct Totals {
    uint64_t observed=0, hints=0, checkpoints=0, full=0, early=0, positive=0,
             proposals=0, decisions=0, repeated_buckets=0, link_wraps=0, ring_wraps=0,
             direct_pushes=0, near_distance=0, far_distance=0;
} stats;

void check(bool ok, const char* problem) {
    if (!ok) throw std::runtime_error(problem);
}

U hash_at(const std::vector<Byte>& bytes,U pos) {
    U x=0;
    for(U k=pos>3?pos-3:0;k<pos;++k) x=256*x+bytes[k];
    x^=x<<13; x^=x>>17; x^=x<<5;
    return (x^(x>>14)) & 16383;
}

// Full, non-wrapping index over committed observations. No speculative
// byte is inserted into these buckets.
class History {
    std::vector<std::vector<U>> bins{16384};
public:
    std::vector<Byte> bytes;
    Hint lookup() const {
        const U t=U(bytes.size());
        const auto& entries=bins[hash_at(bytes,t)];
        Hint best{};
        for (U k=0;k<8 && k<entries.size();++k) {
            U j=entries[entries.size()-1-k], d=t-j;
            if (d+3>8192) break;
            U len=std::min({32u,j,8192-d});
            while (len>=3 && std::memcmp(bytes.data()+j-len,bytes.data()+t-len,len)) --len;
            if (len<3 || len<best.length) continue;
            if (len>best.length) best={d,len,0,bytes[j]};
            else if (best.value!=bytes[j]) best.consensus=2;
            else if (!best.consensus) best.consensus=1;
        }
        return best;
    }
    void append(Byte x) {
        U t=U(bytes.size());
        if(t>=3) bins[hash_at(bytes,t)].push_back(t);
        bytes.push_back(x);
    }
};

int q7(U q) {
    check(q>0 && q<65536,"invalid numerator");
    const int normalize=__builtin_clz(q)-16;
    return 128*normalize+int((65536-(q<<normalize))/256);
}
U adjusted(U py,bool same,U step) {
    if (!step) return py;
    U r=same?65536-py:py;
    U other=step<=10 ? r-r/(1u<<(11-step)) : std::max(1u,r/(1u<<(step-9)));
    return same?65536-other:other;
}

struct Expected {int gain=0; U length=0, pushes=0; bool repeated=false;};
Expected copied(const Model13& m, const State& initial, U distance, const std::vector<Byte>& bytes) {
    State s=initial;
    Expected e;
    int total=0;
    const U start=s.mem.pos;
    check(start==bytes.size() && distance>=33 && distance<=std::min(8192u,start),"source bounds");
    U hashes[12]{};
    for(U i=0;i<12;++i) {
        const U index=start-distance+i;
        check(index<start && index+22<=start,"source crossed observation time");
        Byte x=bytes.at(index);
        check(s.mem.previous(distance)==x,"ring pointer");
        Hint h=s.mem.read();
        auto p=s.choose(m.w,s.anchor());
        U surprise=0;
        for(U b=0;b<8;++b){
            U prefix=(256+x)>>(8-b);
            U q=m.tree.prob(s.mem.h,prefix);
            U y=(x>>(7-b))&1;
            U py=y?q:65536-q, base=py;
            U bucket=(surprise>=1)+(surprise>=2)+(surprise>=4);
            if(h.length && ((256+h.value)>>(8-b))==prefix){
                bool same=((h.value>>(7-b))&1)==y;
                U qp=same?py:65536-py;
                U band=(qp>=8192)+(qp>=16384)+(qp>=32768);
                U addr=((((h.level()*5+h.age())*8+b)*4+bucket)*3+h.consensus)*4+band;
                base=adjusted(py,same,m.gate.action.at(addr));
            }
            if (p.offset && ((256+p.value)>>(8-b))==prefix) {
                bool same=((p.value>>(7-b))&1)==y;
                U action=m.w.strength.at(p.group*32+b*4+bucket);
                total+=q7(base)-q7(adjusted(base,same,action));
            }
            surprise+=(py<32768)+(py<16384)+(py<8192)+(py<4096);
        }
        total-=32;
        if(total>e.gain){e.gain=total;e.length=i+1;}
        if(total<e.gain-256) break;
        hashes[i]=s.mem.slot();
        for(U j=0;j<i;++j) e.repeated|=hashes[j]==hashes[i];
        s.push(m.w,h,x);
        ++e.pushes;
    }
    return e;
}

void verify_restored(const State& current, const State& saved){
    check(!std::memcmp(&current,&saved,sizeof(State)),"state bytes changed after rollback");
}

void differential(const Model13& m,State& s,const History& hist,Candidate c){
    State saved;
    std::memcpy(&saved,&s,sizeof(State));
    Expected e=copied(m,s,c.distance,hist.bytes);
    trial(m,s,c);
    verify_restored(s,saved);
    check(c.gain==e.gain && c.length==e.length,"wrong best gain or span length");
    ++stats.checkpoints;
    stats.full+=e.pushes==12;
    stats.early+=e.pushes<12;
    stats.positive+=e.gain>0;
    stats.repeated_buckets+=e.repeated;
    stats.link_wraps+=(s.mem.pos%8192+e.pushes>8192);
    stats.ring_wraps+=(s.mem.pos%16384+e.pushes>16384);
    stats.near_distance+=c.distance==33;
    stats.far_distance+=c.distance==8192;
}

void test_stream(const Model13& m,const std::vector<Byte>& data){
    State s{};
    History history;
    for (Byte x:data){
        const U n=U(history.bytes.size());
        check(s.mem.pos==n && s.mem.slot()==hash_at(history.bytes,n),"position or hash");
        Hint h=s.mem.read(), oracle=history.lookup();
        check(h.length==oracle.length && h.distance==oracle.distance &&
              h.consensus==oracle.consensus && h.value==oracle.value,"hint differs from full index");
        stats.hints+=h.length!=0;
        const bool edge=(n%8192>=8180 || n%8192<12);
        if(edge || !(n%173)) {
            // Exercise every speculative push count, including the empty journal.
            State saved;
            std::memcpy(&saved,&s,sizeof(State));
            for(U count=0;count<=12;++count){
                Journal journal(s);
                for(U j=0;j<count;++j) {
                    journal.push(s,m.w,s.mem.read(),Byte(j*3+n));
                    ++stats.direct_pushes;
                }
                journal.restore(s);
                verify_restored(s,saved);
            }
            if(n>=33) differential(m,s,history,Candidate{33});
            if(n>=8192) differential(m,s,history,Candidate{8192});
            if(n>=64) differential(m,s,history,Candidate{64});
        }

        Decision d=proposals(s,m.w,h);
        if(d.count) {
            auto a=s.anchor();
            check(a.gap+a.fork.dist+a.fork.len<=std::min(n,8192u),"anchor outside history");
            State saved;
            std::memcpy(&saved,&s,sizeof(State));
            auto actual=decide(m,s,h);
            verify_restored(s,saved);
            ++stats.decisions;
            check(actual.count==d.count,"candidate count");
            int high=-1,second=0;
            U pick=0;
            for(U j=0;j<d.count;++j){
                Candidate c=d.options[j];
                check(c.distance>=33 && c.distance<a.start() && a.start()-c.distance<=24,
                      "proposal outside observed range");
                ++stats.proposals;
                differential(m,s,history,c);
                auto expected=copied(m,s,c.distance,history.bytes);
                auto got=actual.options[j];
                check(got.gain==expected.gain && got.length==expected.length,"decision score");
                if(expected.gain>high){second=std::max(0,high);high=expected.gain;pick=j;}
                else second=std::max(second,expected.gain);
            }
            check(actual.chosen==pick && actual.margin==high-second,"wrong winner or margin");
        }
        s.push(m.w,h,x);
        history.append(x);
        ++stats.observed;
    }
}

} // namespace

int main(int argc, char** argv) try {
    if(argc!=4) throw std::runtime_error("expected tree, gate, bridge");
    auto model=Model13::load(argv[1],argv[2],argv[3]);
    for (U q=1;q<65536;++q) check(q7(q)==cost(q),"Q7 value");
    test_stream(model,std::vector<Byte>(32794,Byte('X')));
    std::mt19937 rng(1313);
    std::vector<Byte> random(70000);
    for(auto& x:random) x=Byte(rng());
    test_stream(model,random);

    // Repeated rare, high-salience prefixes with changing suffixes exercise
    // actual candidate generation; d=64 reproduces the previous block.
    std::vector<Byte> repeated;
    std::vector<Byte> key(13);
    for(auto& x:key) x=Byte(rng());
    for(U block=0;block<32;++block) {
        repeated.insert(repeated.end(),key.begin(),key.end());
        repeated.push_back(Byte(block));
        for(U j=14;j<64;++j) repeated.push_back(Byte(" periodic replay"[j%16]));
    }
    test_stream(model,repeated);
    check(stats.proposals && stats.positive && stats.full && stats.early &&
          stats.repeated_buckets && stats.link_wraps && stats.ring_wraps,"missing case coverage");
    std::cout<<"{\"observed\":"<<stats.observed<<",\"matched\":"<<stats.hints
             <<",\"trials\":"<<stats.checkpoints<<",\"complete\":"<<stats.full
             <<",\"stopped\":"<<stats.early<<",\"positive\":"<<stats.positive
             <<",\"proposals\":"<<stats.proposals<<",\"decisions\":"<<stats.decisions
             <<",\"repeat_slot\":"<<stats.repeated_buckets<<",\"wrap8192\":"<<stats.link_wraps
             <<",\"wrap16384\":"<<stats.ring_wraps<<",\"distance33\":"<<stats.near_distance
             <<",\"distance8192\":"<<stats.far_distance<<",\"direct_journal_pushes\":"<<stats.direct_pushes<<",\"mismatches\":0}\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
