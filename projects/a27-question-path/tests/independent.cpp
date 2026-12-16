// Include only the local tree, match primitives and model math from our
// independent A26 replay. The production forward implementation is not linked.
#include "independent26.hpp"

using Values=array<int,8>;
struct State {
    vector<array<int,3>> history;
    Values addr{}, raw{}, packed{};
    int tree=0, before_residual=0, total=0, bounded=0, probability=0;
};

static Local tree;
static Odds odds;
static Model model(2);
static const array<vector<int8_t>,2> nets={
    load<int8_t>("many/net.near",pack_size+4),
    load<int8_t>("many/net.far",pack_size+4)
};

vector<State> evaluate(const string& prompt, const string& answer, ofstream& trace) {
    vector<State> result;
    string doc=prompt;
    for (unsigned char y:answer) {
        int n=doc.size();
        check(n>=11,"short prompt");
        Sum hist=0;
        for (int k=n-7;k<n;++k) hist=hist*256+uint8_t(doc[k]);
        bool skip=count(doc.end()-11,doc.end(),doc.back())==11;
        vector<Match> matches;
        Match primary{};
        int visited=0;
        for (int j=n-1; j>=3 && n-j<=8189 && visited<8; --j) {
            if (slot(doc,j)!=slot(doc,n)) continue;
            ++visited;
            int limit=min({32,j,8192-n+j}), len=0;
            while (len<limit && doc[n-len-1]==doc[j-len-1]) ++len;
            if (len<3) continue;
            matches.push_back({len,n-j,uint8_t(doc[j])});
            if (primary.length<len) primary=matches.back();
        }
        State base;
        bool conflict=false;
        for (auto m:matches) {
            base.history.push_back({m.length,m.distance,m.byte});
            conflict|=m.byte!=primary.byte;
        }
        Cues cues(doc,n,Word(hist));
        LongWord proposal=model.lookup(hash11(hist,doc,n),primary);
        int prefix=0, surprise=0;
        for (int k=0;k<8;++k) {
            int p=(1<<k)|prefix, shift=7-k;
            State r=base;
            int q=r.tree=tree(hist,p), corrected=q;
            if (!skip) {
                Vote v=pick(matches,prefix,shift,false);
                if (v.bit>=0) {
                    bool compatible=(primary.byte>>(shift+1))==prefix;
                    int table=conflict ? (compatible?1:2) : 0;
                    int action=model.policy[cells*table+address(v,k,surprise,q)];
                    corrected=actual_mass(q,v.bit,action);
                }
                corrected=model.long_step(proposal,corrected,k,prefix,surprise);
            }
            r.before_residual=corrected;
            r.addr=cues.indices(p);
            for (int b=0;b<8;++b) {
                if (skip) r.addr[b]=-1;
                int id=r.addr[b];
                if (id<0) continue;
                int layer=b/4, bank=b%4;
                int weight=nets[layer][id], gain=nets[layer][pack_size+bank];
                r.raw[b]=weight;
                static const int levels[]={0,2,5,9,15,24,38,64};
                int code=(model.pack[id]>>(4*layer))&15;
                int chosen=0;
                for (int i=1;i<8;++i)
                    if (abs(abs(weight)-levels[i])<abs(abs(weight)-levels[chosen])) chosen=i;
                check((code&7)==chosen && (!chosen || (code>7)==(weight<0)), "quantization");
                check(gain>=0 && gain<=5 && model.pack[pack_size+b]==gain,"gain");
                int mag=gain?levels[code&7]*(1<<gain):0;
                r.packed[b]=code>=8?-mag:mag;
                r.total+=r.packed[b];
            }
            check(r.total==model.delta(r.addr),"signed sum");
            r.bounded=clamp(r.total,-1024,1024);
            r.probability=odds(corrected,r.bounded);
            trace.put(char(r.probability&255));
            trace.put(char(r.probability>>8));
            result.push_back(move(r));
            int bit=y>>shift&1, mass=bit?q:Q-q;
            prefix=prefix*2+bit;
            surprise+=(mass<4096)+(mass<8192)+(mass<16384)+(mass<32768);
        }
        doc+=char(y);
    }
    return result;
}

// First fourteen columns are shared summaries. Then follow eight entrywise
// comparisons for each of addresses, signed pre-pack weights and scaled deltas.
void compare(const vector<State>& a,const vector<State>& b) {
    check(a.size()==b.size() && !a.empty(),"answer alignment");
    array<int,38> counts{};
    for (size_t j=0;j<a.size();++j) {
        const auto& x=a[j];
        const auto& y=b[j];
        counts[0]+=x.history!=y.history;
        counts[1]+=x.tree!=y.tree;
        counts[2]+=x.before_residual!=y.before_residual;
        int index=3;
        for (auto feature:{&State::addr,&State::raw,&State::packed}) {
            const auto& p=x.*feature;
            const auto& q=y.*feature;
            counts[index++]+=p!=q;
            counts[index++]+=!equal(p.begin(),p.begin()+4,q.begin());
            counts[index++]+=!equal(p.begin()+4,p.end(),q.begin()+4);
        }
        counts[12]+=x.total!=y.total;
        counts[13]+=x.bounded!=y.bounded;
        for (int lane=0;lane<8;++lane) {
            counts[14+lane]+=x.addr[lane]!=y.addr[lane];
            counts[22+lane]+=x.raw[lane]!=y.raw[lane];
            counts[30+lane]+=x.packed[lane]!=y.packed[lane];
        }
    }
    size_t changed=0;
    for (size_t j=0;j<a.size();++j) changed+=a[j].probability!=b[j].probability;
    cout<<a.size()<<' '<<changed;
    for (int c:counts) cout<<' '<<c;
    cout<<'\n';
}

int main(int argc,char** argv) try {
    check(argc==2,"output path required");
    ofstream trace(argv[1],ios::binary);
    string x,y,a,b;
    while (getline(cin,x,'\0')) {
        check(getline(cin,y,'\0') && getline(cin,a,'\0') && getline(cin,b,'\0'),"pair");
        auto xx=evaluate(x,a,trace);
        auto xy=evaluate(x,b,trace);
        auto yx=evaluate(y,a,trace);
        auto yy=evaluate(y,b,trace);
        compare(xx,yx);
        compare(xy,yy);
    }
    trace.close();
    check(cin.eof() && trace,"trace");
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
