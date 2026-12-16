// Scalar match and calibration primitives from A25 tests/check25.cpp. Uses raw document indices rather than ring buffers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Word=uint32_t;
using Sum=uint64_t;
constexpr int Q=65536, cells=15360;
constexpr Sum unit=1<<18;
void check(bool ok, const char *msg) {
    if (!ok) throw runtime_error(msg);
}

struct Local {
    vector<Word> nodes;
    Local() {
        ifstream in("../a25/tree.512",ios::binary);
        Word header[4]{};
        in.read(reinterpret_cast<char*>(header),16);
        check(header[0]==0x38414742 && header[1]==7 && !header[3] &&
              header[2]>=256 && header[2]*4+16<=524288,"tree header");
        nodes.resize(header[2]);
        in.read(reinterpret_cast<char*>(nodes.data()),nodes.size()*4);
        check(in && in.peek()==EOF,"tree framing");
        for (Word i=1;i<nodes.size();++i) {
            Word n=nodes[i];
            if (n>>31) {
                Word l=n&0xffffff;
                check(l>i && l+1<nodes.size() && ((n>>24)&127)<56,"tree branch");
            } else check(n>=1 && n<Q,"q16");
        }
    }
    int operator()(Sum h,Word id) const {
        while (nodes[id]>>31) {
            Word n=nodes[id];
            id=(n&0xffffff)+((h>>((n>>24)&63))&1);
        }
        return nodes[id];
    }
};

int slot(const string& raw, int pos) {
    Word x=0;
    for (int i=pos-3; i<pos; ++i) x=256*x+uint8_t(raw[i]);
    x^=x<<13;
    x^=x>>17;
    x^=x<<5;
    return (x^(x>>14))%16384;
}

struct Match { int length, distance, byte; };
struct Vote { int bit=-1, length=0, distance=0, consensus=0; };
Vote pick(const vector<Match>& matches, int prefix, int shift, bool single) {
    Vote v;
    int first=-1, size=0, ones=0;
    for (const auto& m:matches) {
        if (m.length<v.length || (!single && (m.byte>>(shift+1)) != prefix)) continue;
        if (m.length>v.length) {
            first=m.byte;
            size=ones=0;
            v={m.byte>>shift&1,m.length,m.distance,0};
        }
        int bit=(m.byte>>shift)&1;
        if (++size>1 && v.consensus<2)
            v.consensus=(single ? first!=m.byte : v.bit!=bit) ? 2 : 1;
        ones+=bit;
    }
    if (!size || (single && (first>>(shift+1)) != prefix)) return Vote{};
    if (!single && ones*2!=size) v.bit=ones*2>size;
    return v;
}

int address(Vote v,int k,int surprise,int q) {
    static const int length[]={4,5,6,8,12,16,24};
    static const int distance[]={33,129,513,2049};
    int slot=upper_bound(begin(length),end(length),v.length)-begin(length);
    slot=5*slot+(upper_bound(begin(distance),end(distance),v.distance)-begin(distance));
    slot=8*slot+k;
    slot=4*slot+(surprise>=1)+(surprise>=2)+(surprise>=4);
    slot=3*slot+v.consensus;
    int agreement=v.bit ? q : Q-q;
    return 4*slot+(agreement>=8192)+(agreement>=16384)+(agreement>=32768);
}

// Work with probability assigned to the observed outcome. A candidate supplies
// either agreement or disagreement with it. The model never uses this outcome.
int actual_mass(int mass, bool agrees, int action) {
    if (!action) return mass;
    int contrary=agrees ? Q-mass : mass;
    int residual=action<=10 ? contrary-contrary/(1<<(11-action))
                            : max(1,contrary/(1<<(action-9)));
    return agrees ? Q-residual : residual;
}

Word fixed_log(Word x) {
    Sum y=x;
    Word integer=0, fraction=0;
    while (y<0x80000000ull) { ++integer; y*=2; }
    for (int i=0;i<18;++i) {
        y=y*y>>31;
        fraction=2*fraction+(y>>32);
        if (y>>32) y/=2;
    }
    return (integer-15)*unit-fraction;
}

struct Trainer {
    vector<array<Sum,16>> loss;
    array<uint8_t,cells> gate{};
    Sum events=0;
    Trainer():loss(cells) {}
    void fit() {
        // At each level aggregate leaf risks directly, then overwrite contiguous
        // ranges only when a child exceeds its inherited action by eight bits.
        for (int groups:{1,8,40,320,1280,3840,cells}) {
            int stride=cells/groups;
            for (int lo=0;lo<cells;lo+=stride) {
                array<Sum,16> costs{};
                for (int i=lo;i<lo+stride;++i)
                    for (int a=0;a<16;++a) costs[a]+=loss[i][a];
                int best=min_element(costs.begin(),costs.end())-costs.begin();
                if (groups==1 || costs[best]+8*unit<costs[gate[lo]])
                    fill_n(gate.begin()+lo,stride,best);
            }
        }
    }
};

// Each table sees only its own active events. Pooling leaf risks from the
// three partitions before selecting actions independently recreates A25.
struct Policy {
    Trainer bins[3], pooled;
    void seal(const string& name) {
        ofstream f("check/"+name+".ref",ios::binary);
        for (auto& b:bins) {
            b.fit();
            f.write(reinterpret_cast<const char*>(b.gate.data()),cells);
            for (int i=0;i<cells;++i)
                for (int a=0;a<16;++a) pooled.loss[i][a]+=b.loss[i][a];
            cout<<b.events<<' ';
        }
        f.close();
        check(bool(f),"table export");
        pooled.fit();
    }
};
struct Part { int bytes=0; double bits[5]{}; };
int main() try {
    Local model;
    Policy policy[2];
    array<Word,Q> cost{};
    array<double,Q> exact{};
    for (int i=1;i<Q;++i) {
        cost[i]=fixed_log(i);
        exact[i]=-log2(double(i)/Q);
    }
    cout<<setprecision(17);
    for (int stage=0;stage<2;++stage) {
        ifstream stream(stage?"extra":"../a25/cal",ios::binary);
        check(bool(stream),"input");
        string raw;
        Sum total=0;
        while (getline(stream,raw,'\0')) {
            check(!raw.empty(),"empty segment");
            for (int i=0;i<7;++i) check(stream.get()==0,"separator");
            total+=raw.size();
            vector<vector<int>> postings(16384);
            vector<Match> matches;
            Part parts[3]{};
            Sum h=0;
            for (int i=0;i<int(raw.size());++i) {
                matches.clear();
                if (i>=4) {
                    const auto& positions=postings[slot(raw,i)];
                    for (int s=0;s<min<int>(8,positions.size());++s) {
                        int j=positions[positions.size()-1-s], d=i-j;
                        int allowed=min({32,j,8192-d}), len=0;
                        while (len<allowed && raw[i-len-1]==raw[j-len-1]) ++len;
                        if (len>=3) matches.push_back({len,d,uint8_t(raw[j])});
                    }
                }
                // Compare all valid historical continuations to the original
                // winner, independently of which high bits survive later.
                auto primary=max_element(matches.begin(),matches.end(),
                        [](Match a,Match b){return a.length<b.length;});
                bool any_conflict=false, longest_conflict=false;
                for (auto m:matches) if (m.byte!=primary->byte) {
                    any_conflict=true;
                    if (m.length==primary->length) longest_conflict=true;
                }
                auto& part=parts[matches.empty()?0:any_conflict?2:1];
                ++part.bytes;
                int prefix=0, surprise=0;
                for (int k=0;k<8;++k) {
                    int shift=7-k;
                    int q=model(h,(1<<k)+prefix);
                    Vote votes[]={pick(matches,prefix,shift,true),pick(matches,prefix,shift,false)};
                    bool lost=primary!=matches.end() && (primary->byte>>(8-k))!=prefix;
                    int which[]={any_conflict ? 1+longest_conflict : 0,
                                 any_conflict ? 1+lost : 0};
                    int y=(uint8_t(raw[i])>>shift)&1;
                    int mass=y?q:Q-q;
                    if (stage) part.bits[0]+=exact[mass];
                    for (int j=0;j<2;++j) {
                        auto v=votes[j];
                        if (v.bit<0) {
                            if (stage) {
                                part.bits[1+j]+=exact[mass];
                                part.bits[3+j]+=exact[mass];
                            }
                            continue;
                        }
                        int id=address(v,k,surprise,q);
                        auto& bin=policy[j].bins[which[j]];
                        if (stage) {
                            auto a=policy[j].pooled.gate[id];
                            part.bits[1+j]+=exact[actual_mass(mass,v.bit==y,a)];
                            part.bits[3+j]+=exact[actual_mass(mass,v.bit==y,bin.gate[id])];
                        } else {
                            ++bin.events;
                            for (int a=0;a<16;++a)
                                bin.loss[id][a]+=cost[actual_mass(mass,v.bit==y,a)];
                        }
                    }
                    surprise+=(mass<32768)+(mass<16384)+(mass<8192)+(mass<4096);
                    prefix=2*prefix+y;
                }
                if (i>=3) postings[slot(raw,i)].push_back(i);
                h=h*256+uint8_t(raw[i]);
            }
            if (stage) {
                for (const auto& p:parts) {
                    cout<<p.bytes<<' ';
                    for (double v:p.bits) cout<<v<<' ';
                }
                cout<<'\n';
            }
        }
        check(stream.eof() && total,"read");
        if (!stage) {
            check(total==(1<<20),"calibration size");
            policy[0].seal("one");
            policy[1].seal("many");
            cout<<'\n';
        }
    }
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
