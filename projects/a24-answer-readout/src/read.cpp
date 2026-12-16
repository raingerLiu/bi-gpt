#include "index.hpp"
#include <iostream>
#include <map>
#include <set>
#include <numeric>
using namespace a22;
using namespace std;
using I=int64_t;
constexpr U SIZE=1<<18;
struct Window{U x,y,d,c,score;};
struct Sample{
    string q;
    vector<Window> v;
    set<string> gold[2];
    bool read(ifstream& input,ifstream& win,ifstream* target=nullptr){
        if(!getline(input,q))return false;
        Big ns;
        U seen,n;
        if(!(win>>ns>>seen>>n)||n>8)throw runtime_error("window");
        v.resize(n);
        for(auto& r:v)if(!(win>>r.x>>r.y>>r.d>>r.c>>r.score))throw runtime_error("short");
        if(target)for(auto& g:gold){
            if(!(*target>>n))throw runtime_error("targets");
            for(U i=0;i<n;i++){string w;*target>>w;g.insert(w);}
            if(g.size()!=n)throw runtime_error("count");
        }
        return true;
    }
};
static string lower(const B* raw,U n){
    string w;
    for(U j=0;j<n;j++)w+=char(fold(raw[j]));
    return w;
}
struct Query{
    set<string> keys;
    U kind=0;
    explicit Query(const string& q){
        const B* p=(const B*)q.data();
        spans(p,q.size(),[&](U j,U n){
            if(keys.empty())kind=addr(p+j,n)&255;
            keys.insert(lower(p+j,n));
        });
    }
};
struct Candidate{
    U start=0,n=0,frequency=0,shape=0,first=0,mask=0,occ=0;
    U gap=999,left=0,closest=999,matching=0,rankMatches=0;
    vector<U> f;
    void features(const Query& ask,bool blind){
        U freq=31-__builtin_clz(frequency), docs=__builtin_popcount(mask);
        U dist=gap>>4,nearby=min(7u,closest>>3), repeat=min(7u,occ);
        U coverage=min(5u,matching), length=min(10u,n);
        // Each address is the indicator of a conjunction of small categorical values.
        auto add=[&](U group,U x,U y=0,U z=0){
            U h=(group<<24)|(x<<16)|(y<<8)|z;
            h+=h<<10;h^=h>>6;h+=h<<3;h^=h>>11;h+=h<<15;
            f.push_back((h^(h>>16))&(SIZE-1));
        };
        f.reserve(30);
        add(1,freq);add(2,docs);add(3,repeat);add(4,first);
        add(5,dist);add(6,shape);add(7,length);add(8,left);
        add(9,freq,docs);add(10,freq,repeat);add(11,docs,first);
        add(12,shape,freq>>2);add(13,shape,docs);add(14,shape,length);
        add(15,dist,docs);add(16,dist,left);
        if(blind)return;
        add(17,nearby);add(18,coverage);add(19,min(5u,rankMatches));
        add(20,nearby,coverage);add(21,nearby,shape);add(22,coverage,docs);
        add(23,ask.kind,shape);add(24,ask.kind,freq>>2);add(25,ask.kind,nearby);
        add(26,ask.kind,docs);add(27,ask.kind,left);add(28,ask.kind,length);
    }
    I value(const vector<I>& weights)const{
        I s=0;
        for(U k:f)s+=weights[k];
        return s;
    }
    I rule()const{
        return (I(__builtin_popcount(mask))<<32)+(I(occ)<<20)+(I(256-gap)<<8)+__builtin_clz(frequency);
    }
};
using Pool=map<string,Candidate>;
static Pool extract(const Sample& s,const string& cue,const Index& idx,bool blind){
    Query q(s.q),ask(cue);
    Pool pool;
    auto raw=idx.text.data();
    for(U i=0;i<s.v.size();i++){
        auto& r=s.v[i];
        if(!(idx.start.at(r.d)<=r.x && r.x<=r.c && r.c<r.y && r.y<=idx.start.at(r.d+1)-8))throw runtime_error("position");
        vector<U> hits;
        set<string> covered;
        if(!blind)spans(raw+r.x,r.y-r.x,[&](U j,U n){
            string word=lower(raw+r.x+j,n);
            if(ask.keys.count(word)){hits.push_back(r.x+j);covered.insert(word);}
        });
        spans(raw+r.x,r.y-r.x,[&](U j,U n){
            U at=r.x+j,h=addr(raw+at,n);
            U count=idx.head[h+1]-idx.head[h];
            if(!count || count>(idx.pos.size()>>12) || q.keys.count(lower(raw+at,n)))return;
            U len=n+(at+n<r.y && valid(raw[at+n]));
            auto& c=pool[lower(raw+at,len)];
            if(!c.occ){
                c.start=at;c.n=len;c.frequency=count;c.first=i;
                U first=raw[at];
                c.shape=first<='9'?2:first<='Z'?1:0;
                c.rankMatches=covered.size();
            }
            c.mask|=1u<<i;
            ++c.occ;
            U gap=at<r.c?r.c-at:at-r.c;
            if(gap<c.gap){c.gap=gap;c.left=at<r.c;}
            c.matching=max(c.matching,U(covered.size()));
            for(auto x:hits)c.closest=min(c.closest,at<x?x-at:at-x);
        });
    }
    for(auto& [w,c]:pool)c.features(ask,blind);
    return pool;
}
struct Pair{vector<Candidate> good,bad;};
static const Candidate& winner(const vector<Candidate>& v,const vector<I>& weights){
    const Candidate* best=nullptr;
    I score=0;
    for(auto& c:v){
        I x=c.value(weights);
        if(!best || x>score){score=x;best=&c;}
    }
    return *best;
}
static void train(const vector<Sample>& samples,const Index& idx,string mode,const string& path){
    vector<Pair> rows;
    for(auto& s:samples){
        auto& y=s.gold[mode=="shuffle"];
        if(y.empty())continue;
        auto pool=extract(s,s.q,idx,mode=="blind");
        Pair p;
        for(auto& [w,c]:pool)(y.count(w)?p.good:p.bad).push_back(move(c));
        if(p.good.size()!=y.size())throw runtime_error("gold");
        if(!p.bad.empty())rows.push_back(move(p));
    }
    vector<I> now(SIZE),sum(SIZE);
    I remaining=I(rows.size())<<2;
    U updates=0;
    for(U epoch=0;epoch<4;epoch++){
        for(auto& v:rows){
            auto& yes=winner(v.good,now);
            auto& no=winner(v.bad,now);
            if(yes.value(now)<no.value(now)+8){
                for(U k:yes.f){++now[k];sum[k]+=remaining;}
                for(U k:no.f){--now[k];sum[k]-=remaining;}
                ++updates;
            }
            --remaining;
        }
    }
    ofstream store(path,ios::binary);
    store.write((char*)sum.data(),SIZE*sizeof(I));
    store.close();
    if(!store || remaining)throw runtime_error("store");
    cout<<rows.size()<<' '<<updates<<' ';
}
static void predict(const vector<Sample>& samples,const Index& idx,string mode,string path,const string& output){
    vector<I> w(SIZE);
    if(mode!="static"){
        ifstream f(path,ios::binary);
        if(!f.read((char*)w.data(),SIZE*sizeof(I))||f.peek()!=EOF)throw runtime_error("weight");
    }
    ofstream out(output);
    for(U i=0;i<samples.size();i++){
        auto& s=samples[i];
        auto& cue=mode=="wrong"?samples[i+1<samples.size()?i+1:0].q:s.q;
        Big t=nanos(CLOCK_MONOTONIC);
        auto pool=extract(s,cue,idx,mode=="blind");
        vector<pair<I,U>> order;
        for(auto& [word,c]:pool)order.emplace_back(-(mode=="static"?c.rule():c.value(w)),c.start);
        U n=min(5u,U(order.size()));
        partial_sort(order.begin(),order.begin()+n,order.end());
        string copy;
        for(U j=0;j<n;j++){
            U k=order[j].second;
            while(valid(idx.text[k]))copy+=char(idx.text[k++]);
            copy+=' ';
        }
        out<<nanos(CLOCK_MONOTONIC)-t<<' '<<pool.size()<<' '<<n;
        for(U j=0;j<n;j++)out<<' '<<order[j].second<<' '<<-order[j].first;
        out<<' '<<copy<<'\n';
    }
    out.close();
    if(!out)throw runtime_error("outputs");
}
int main(int argc,char** argv){
    if(argc!=9)return 2;
    Big t=nanos();
    Index idx(argv[1]);idx.load(argv[2]);
    ifstream questions(argv[3]),windows(argv[4]);
    bool fit=string(argv[5])!="-";
    ifstream targets;
    if(fit)targets.open(argv[5]);
    string mode=argv[6];
    vector<Sample> samples;
    while(true){
        Sample s;
        if(!s.read(questions,windows,fit?&targets:nullptr))break;
        samples.push_back(move(s));
    }
    string extra;
    if(!questions.eof() || windows>>extra || (fit && targets>>extra))return 3;
    Big loaded=nanos();
    if(fit)train(samples,idx,mode,argv[7]);
    else predict(samples,idx,mode,argv[7],argv[8]);
    cout<<loaded-t<<' '<<nanos()-loaded<<' '<<peak()<<'\n';
}
