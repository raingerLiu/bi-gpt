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
        ifstream in("../a25/tree.8192",ios::binary);
        Word header[4]{};
        in.read(reinterpret_cast<char*>(header),16);
        check(header[0]==0x38414742 && header[1]==7 && !header[3] &&
              header[2]>=256 && header[2]*4+16<=8388608,"tree header");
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

// If mass is P(y=1), agrees is true when the candidate bit is one.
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

constexpr int pack_size=1<<23, table_count=130048;
constexpr Sum mask56=(Sum(1)<<56)-1;
const array<string,3> names={"single","one","many"};

template<class T> vector<T> load(const string& path, size_t n) {
    ifstream f(path,ios::binary);
    vector<T> result(n);
    f.read(reinterpret_cast<char*>(result.data()),n*sizeof(T));
    check(f && f.peek()==EOF,"unexpected weights or length");
    return result;
}

struct Odds {
    array<int,Q> logits{};
    array<int,8193> inverse{};
    Odds() {
        for (int i=1;i<Q;i++) {
            int diff=int(fixed_log(Q-i))-int(fixed_log(i));
            logits[i]=(diff+(diff>=0?512:-512))/1024;
        }
        for (int z=-4096;z<=4096;++z) {
            auto [x,y]=equal_range(logits.begin()+1,logits.end(),z);
            int a=x-logits.begin(), b=y-logits.begin();
            if (x!=y) inverse[z+4096]=(a+b)/2;
            else {
                check(a>1 && a<Q,"odds bounds");
                inverse[z+4096]=z-logits[a-1]<=logits[a]-z?a-1:a;
            }
        }
    }
    int operator()(int q, int delta) const {
        if (!delta) return q;
        return inverse[clamp(4096+logits[q]+clamp(delta,-1024,1024),0,8192)];
    }
};

Sum permute(Sum x) {
    for (auto [right,left]:{pair{23,13},pair{17,7},pair{31,29}}) {
        x^=x>>right;
        x=x*((Sum(1)<<left)+1)&mask56;
    }
    return x^(x>>11);
}
Sum hash11(Sum history, const string& doc, int i) {
    Word older=0;
    for (int j=i-11;j<i-7;++j) older=256*older+uint8_t(doc[j]);
    return permute((history&mask56)^permute(older));
}

Word scramble(Word v) {
    v*=1025;
    v=(v^(v>>6))*9;
    v=(v^(v>>11))*32769;
    v=(v^(v>>16))*129;
    return v^(v>>13);
}

struct Cues {
    Word keys[8]{};
    bool used[8]{};
    Cues(const string& doc,int pos,Word recent) {
        const Word tail[]={recent&0xffffff,0,recent&65535,recent};
        for (int level=0;level<2;++level) {
            int first=level ? 12 : 1, last=min(level?64:11,pos);
            int start=level ? 12 : 5;
            auto lower=[&](int d) {return uint8_t(doc[pos-d])|32;};
            Word raw=0, word=0;
            if (pos>=start+3)
                for (int d=start;d<start+4;++d) raw=256*raw+uint8_t(doc[pos-d]);
            // Traverse right to left. A qualifying run needs a delimiter at
            // each side, both strictly inside the selected range.
            for (int d=first;d<=last;) {
                int end=d;
                Word tag=1;
                while (d<=last && lower(d)>='a' && lower(d)<='z') {
                    tag=33*tag^lower(d);
                    ++d;
                }
                if (end>first && d<=last && d-end>=3) {word=tag|1;break;}
                ++d;
            }
            for (int bank=0;bank<4;++bank) {
                Word x=bank?word:raw;
                keys[4*level+bank]=scramble(x)^tail[bank];
                used[4*level+bank]=x!=0;
            }
        }
    }
    array<int,8> indices(Word prefix) const {
        array<int,8> ids{};
        Word salt=(prefix<<24)^(prefix<<9)^prefix;
        for (int j=0;j<8;++j)
            ids[j]=used[j] ? ((j%4)<<21)+int(scramble(keys[j]^salt)%2097152) : -1;
        return ids;
    }
};

struct LongWord {
    int word=-1, group=0;
};

struct Model {
    vector<uint8_t> policy, pack, table;
    int gain[8]{};
    explicit Model(int mode) {
        const string path=names[mode]+"/";
        policy=load<uint8_t>(path+"policy.bin",cells*(mode?3:1));
        pack=load<uint8_t>(path+"out.pack",pack_size+8);
        table=load<uint8_t>(path+"long.bin",table_count*32+16384);
        check(*max_element(policy.begin(),policy.end())<=15 &&
              *max_element(table.end()-16384,table.end())<=15,"action bounds");
        for (int j=0;j<8;++j) {
            int code=pack[pack_size+j];
            check(code<=5,"gain");
            gain[j]=code?1<<code:0;
        }
    }
    LongWord lookup(Sum key, const Match& primary) const {
        int bucket=key%131072;
        if (bucket>=table_count) return {};
        for (int pos=bucket*32;pos<(bucket+1)*32;pos+=8) {
            Sum entry=0;
            for (int j=7;j>=0;--j) entry=entry*256+table[pos+j];
            if (!entry) break;
            if (entry>>16 != key>>17) continue;
            int v=entry&255;
            int relation=!primary.length ? 0 : v!=primary.byte ? 1 : primary.length<8 ? 2 : 3;
            return {v,4*int((entry>>8)&31)+relation};
        }
        return {};
    }
    int long_step(LongWord word, int q, int k, int prefix, int surprise) const {
        if (word.word<0 || (word.word>>(8-k))!=prefix) return q;
        bool bit=(word.word>>(7-k))&1;
        int confidence=bit?q:Q-q;
        int band=(confidence>=8192)+(confidence>=16384)+(confidence>=32768);
        int cost=(surprise>=1)+(surprise>=2)+(surprise>=4);
        int id=((word.group*8+k)*4+cost)*4+band;
        return actual_mass(q,bit,table[table_count*32+id]);
    }
    int delta(const array<int,8>& ids) const {
        static constexpr int mag[]={0,2,5,9,15,24,38,64};
        int result=0;
        for (int j=0;j<8;++j) if (ids[j]>=0 && gain[j]) {
            int code=(pack[ids[j]]>>(j>=4?4:0))&15;
            result+=(code>=8?-1:1)*mag[code%8]*gain[j];
        }
        return result;
    }
};

struct Stats {
    int n=0, conflict=0, skipped=0, both=0;
    double total[3]{}, clash[3]{}, protected_clash[3]{};
    void print() const {
        cout<<n<<' '<<conflict<<' '<<skipped<<' '<<both;
        for (auto x:total) cout<<' '<<x;
        for (auto x:clash) cout<<' '<<x;
        for (auto x:protected_clash) cout<<' '<<x;
        cout<<'\n';
    }
};

int main(int argc,char** argv) try {
    check(argc==2,"usage: complete pool1|pool2");
    string pool=argv[1];
    check(pool=="pool1" || pool=="pool2","pool");
    Local tree;
    Odds odds;
    array<double,Q> costs{};
    for (int i=1;i<Q;++i) costs[i]=-log2(double(i)/Q);
    array<Model,3> models={Model(0),Model(1),Model(2)};
    ifstream f("../a25/"+pool,ios::binary);
    ofstream dump[3];
    for (int j=0;j<3;++j) dump[j].open("check/"+names[j]+".pairs",ios::binary);
    cout<<setprecision(17);
    string doc;
    while (getline(f,doc,'\0')) {
        check(!doc.empty(),"segment");
        for (int k=0;k<7;++k) check(f.get()==0,"delimiter");
        Stats stats;
        vector<vector<int>> postings(16384);
        vector<Match> found;
        Sum history=0;
        vector<uint16_t> pairs[3];
        int run=0;
        for (int i=0;i<int(doc.size());++i) {
            found.clear();
            if (i>=4) {
                const auto& positions=postings[slot(doc,i)];
                for (int s=0;s<min<int>(8,positions.size());++s) {
                    int j=positions[positions.size()-1-s], d=i-j;
                    int limit=min({32,j,8192-d}), len=0;
                    while (len<limit && doc[i-1-len]==doc[j-1-len]) ++len;
                    if (len>=3) found.push_back({len,d,uint8_t(doc[j])});
                }
            }
            Match primary{};
            for (auto m:found) if (m.length>primary.length) primary=m;
            bool conflict=false, tied=false, skip=run>=11;
            for (auto m:found) if (m.byte!=primary.byte) {
                conflict=true;
                if (m.length==primary.length) tied=true;
            }
            ++stats.n;
            stats.conflict+=conflict;
            stats.skipped+=skip;
            stats.both+=skip&&conflict;
            LongWord proposal[3];
            if (!skip && i>=11) {
                Sum key=hash11(history,doc,i);
                for (int j=0;j<3;++j) proposal[j]=models[j].lookup(key,primary);
            }
            Cues cues(doc,i,Word(history));
            int prefix=0, surprise=0;
            for (int k=0;k<8;++k) {
                int p=(1<<k)+prefix, shift=7-k;
                int q=tree(history,p);
                int predictions[3]={q,q,q};
                if (!skip) {
                    Vote single=pick(found,prefix,shift,true);
                    Vote multi=pick(found,prefix,shift,false);
                    auto ids=cues.indices(p);
                    for (int j=0;j<3;++j) {
                        const auto& model=models[j];
                        int value=q;
                        Vote v=j==2?multi:single;
                        if (v.bit>=0) {
                            int band=0;
                            if (conflict && j==1) band=tied?2:1;
                            if (conflict && j==2) band=single.bit<0?2:1;
                            int action=model.policy[cells*band+address(v,k,surprise,q)];
                            value=actual_mass(q,v.bit,action);
                        }
                        value=model.long_step(proposal[j],value,k,prefix,surprise);
                        predictions[j]=i<8 ? value : odds(value,model.delta(ids));
                    }
                }
                int outcome=(uint8_t(doc[i])>>shift)&1;
                for (int j=0;j<3;++j) {
                    int value=predictions[j], mass=outcome?value:Q-value;
                    pairs[j].push_back(value);
                    pairs[j].push_back(mass);
                    stats.total[j]+=costs[mass];
                    if (conflict) {
                        stats.clash[j]+=costs[mass];
                        if (skip) stats.protected_clash[j]+=costs[mass];
                    }
                }
                int base_mass=outcome?q:Q-q;
                surprise+=(base_mass<4096)+(base_mass<8192)+(base_mass<16384)+(base_mass<32768);
                prefix=prefix*2+outcome;
            }
            if (i>=3) postings[slot(doc,i)].push_back(i);
            run=(i && doc[i-1]==doc[i]) ? run+1 : 1;
            history=256*history+uint8_t(doc[i]);
        }
        for (int j=0;j<3;++j) dump[j].write(reinterpret_cast<char*>(pairs[j].data()),2*pairs[j].size());
        stats.print();
    }
    for (auto& s:dump) {s.close(); check(bool(s),"trace write");}
    check(f.eof(),"pool read");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
