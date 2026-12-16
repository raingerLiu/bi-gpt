// No A28 scoring or retrieval headers. This header contains our earlier A26
// reference primitives, extracted by independent.py into a temporary directory.
#include "independent26.hpp"

static Local tree;
static Odds odds;
static Model baseline(2);
constexpr Sum rows=1ULL<<22;
constexpr Sum fingerprint=(1ULL<<42)-1;
struct Link {
    vector<Sum> entries;
    array<uint8_t,20> shifts{};
    int hits=0, changed=0;
    Link(const string& name):entries(rows*2) {
        ifstream f("../a28/"+name,ios::binary);
        f.read(reinterpret_cast<char*>(entries.data()),entries.size()*8);
        f.read(reinterpret_cast<char*>(shifts.data()),shifts.size());
        check(f && f.peek()==EOF && *max_element(shifts.begin(),shifts.end())<=5,"weights");
        for (Sum item:entries) if (item)
            check(((item>>48)&255)<20 && item>>56<=192,"slot");
    }
    int get(Sum hash) {
        Sum pos=(hash%rows)*2;
        for (Sum i=pos;i<pos+2;++i) {
            Sum v=entries[i];
            if (!v || (v&fingerprint)!=hash/rows) continue;
            ++hits;
            int w=int(v>>56)-96;
            int code=shifts[(v>>48)&255];
            int delta=code ? clamp(w*(1<<code),-1024,1024) : 0;
            changed+=delta!=0;
            return delta;
        }
        return 0;
    }
};

Link specific("cap"), closest("recent"), reconnected("cap.wrong");
Sum perm64(Sum x) {
    x=(x^(x>>31))*2097153;
    x=(x^(x>>22))*8193;
    x=(x^(x>>25))*17;
    x=(x^(x>>19))*4097;
    x=(x^(x>>28))*131073;
    return x^(x>>27);
}
bool alpha(unsigned char x) {
    return ('a'<=x && x<='z') || ('A'<=x && x<='Z');
}
struct Context {
    Sum capital=0, latest=0;
    Context(const string& text, int i) {
        int left=max(0,i-64), border=i;
        Word fragment=1;
        while (border>left && alpha(text[border-1])) {
            if (i-border==3) return;
            fragment=fragment*32+Word(text[--border]&31);
        }
        // Scan complete runs in chronological order. Always require both
        // non-letter delimiters in range. Retain the last eligible occurrence.
        Sum cap=0, any=0;
        for (int p=left;p<border;) {
            if (!alpha(text[p])) { ++p; continue; }
            int lo=p++;
            while (p<border && alpha(text[p])) ++p;
            if (lo==left || p==border || p-lo<3 || p-lo>24) continue;
            Sum h=1;
            for (int t=p-1;t>=lo;--t) h=h*33^Sum(text[t]|32);
            any=max(Sum(1),h);
            if (text[lo]<='Z') cap=any;
        }
        if (cap) {
            latest=perm64(any)^(Sum(fragment)*64);
            capital=perm64(cap)^(Sum(fragment)*64);
            enabled=true;
        }
    }
    bool enabled=false;
};

static ofstream qtrace, actions;
static Sum active=0, written=0;
array<Word,4> predict(Word base,const Context& ctx,int k,Word prefix) {
    array<Word,4> ps{base,base,base,base};
    if (ctx.enabled && k>=3 && (prefix>>(k-2))==1) {
        Word pivot=1u<<(k-3), last=pivot+prefix%pivot;
        Sum hashes[]={perm64(ctx.capital^last),perm64(ctx.latest^last)};
        int steps[]={specific.get(hashes[0]),closest.get(hashes[1]),reconnected.get(hashes[0])};
        actions.write(reinterpret_cast<char*>(hashes),sizeof hashes);
        for (int arm=0;arm<3;++arm) {
            int16_t delta=steps[arm];
            actions.write(reinterpret_cast<char*>(&delta),2);
            ps[arm+1]=odds(base,delta);
        }
        ++active;
    }
    ++written;
    return ps;
}

array<double,4> run(const string& doc,int begin) {
    vector<array<int,8>> positions(16384);
    vector<int> counts(16384);
    vector<Match> matches;
    array<double,4> losses{};
    vector<uint16_t> q16;
    Sum history=0;
    int run=0;
    for (int i=0;i<int(doc.size());++i) {
        int bucket=i<3?0:slot(doc,i);
        if (i>=begin) {
            bool skip=run>=11;
            matches.clear();
            Match primary{};
            for (int r=1;r<=min(counts[bucket],8);++r) {
                int j=positions[bucket][(counts[bucket]-r)%8], d=i-j;
                int n=0, limit=min({32,j,8192-d});
                while (n<limit && doc[i-1-n]==doc[j-1-n]) ++n;
                if (n>=3) {
                    matches.push_back({n,d,uint8_t(doc[j])});
                    if (primary.length<n) primary=matches.back();
                }
            }
            bool conflict=false;
            for (auto m:matches) conflict|=m.byte!=primary.byte;
            LongWord proposal;
            if (!skip && i>=11) proposal=baseline.lookup(hash11(history,doc,i),primary);
            Cues cues(doc,i,Word(history));
            Context ctx(doc,i);
            int prefix=0,surprise=0;
            for (int k=0;k<8;++k) {
                int p=(1<<k)+prefix, shift=7-k;
                int q=tree(history,p), base=q;
                if (!skip) {
                    Vote v=pick(matches,prefix,shift,false);
                    if (v.bit>=0) {
                        int table=conflict ? 1+((primary.byte>>(8-k))!=prefix) : 0;
                        int action=baseline.policy[table*cells+address(v,k,surprise,q)];
                        base=actual_mass(q,v.bit,action);
                    }
                    base=baseline.long_step(proposal,base,k,prefix,surprise);
                    if (i>=8) base=odds(base,baseline.delta(cues.indices(p)));
                }
                auto pred=predict(base,ctx,k,prefix);
                int bit=(uint8_t(doc[i])>>shift)&1;
                for (int j=0;j<4;++j) {
                    q16.push_back(pred[j]);
                    losses[j]+=16-log2(double(bit?pred[j]:Q-pred[j]));
                }
                int mass=bit?q:Q-q;
                surprise+=(mass<32768)+(mass<16384)+(mass<8192)+(mass<4096);
                prefix=prefix*2+bit;
            }
        }
        if (i>=3) positions[bucket][counts[bucket]++%8]=i;
        run=(i && doc[i-1]==doc[i])?run+1:1;
        history=history*256+uint8_t(doc[i]);
    }
    qtrace.write(reinterpret_cast<char*>(q16.data()),2*q16.size());
    for (double x:losses) cout<<x<<' ';
    cout<<'\n';
    return losses;
}

int main(int argc,char** argv) try {
    check(argc==2,"mode required");
    string mode=argv[1];
    qtrace.open("../a28/check/predictions",ios::binary);
    actions.open("../a28/check/actions",ios::binary);
    cout<<setprecision(17);
    if (mode=="pairs") {
        string x,y,a,b;
        while (getline(cin,x,'\0')) {
            check(getline(cin,y,'\0') && getline(cin,a,'\0') && getline(cin,b,'\0'),"pair");
            run(x+a,x.size());
            run(x+b,x.size());
            run(y+a,y.size());
            run(y+b,y.size());
        }
    } else {
        check(mode=="first" || mode=="second","group");
        ifstream f("../a28/"+mode,ios::binary);
        string doc;
        while (getline(f,doc,'\0')) {
            check(!doc.empty(),"empty");
            for (int j=0;j<7;++j) check(f.get()==0,"separator");
            run(doc,0);
        }
        check(f.eof(),"corpus read");
    }
    qtrace.close();
    actions.close();
    check(qtrace && actions && written>0,"output");
    cout<<written<<' '<<active;
    for (auto m:{&specific,&closest,&reconnected}) cout<<' '<<m->hits<<' '<<m->changed;
    cout<<'\n';
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
