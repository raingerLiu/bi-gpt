#include "search.hpp"
#include <iostream>
#include <unordered_map>
#include <unordered_set>
using namespace a22;
using std::string;
using std::vector;
static const std::unordered_set<string> function={
    "what","which","whose","who","whom","why","how","when","where","many","much","name",
    "did","doe","does","doing","was","were","have","has","had","having","the","that","this",
    "those","these","for","from","into","through","with","and","can","could","should","would",
    "will","may","are","its","their","they","our","your","his","her","there","about","than",
    "been","being","but","also","more","not","you","she","usually","called","known","most"};
inline bool boundary(U x){return x==10 || x=='.'||x=='!'||x=='?'||x==';';}
static string norm(const B* p,U len){
    string t;
    for(U i=0;i<len;i++)t+=char(fold(p[i]));
    return t;
}
static string reduce(const string& q,std::unordered_set<string>& keys){
    string out;
    auto p=(const B*)q.data();
    spans(p,q.size(),[&](U j,U n){
        U end=j+n;
        if(end<q.size() && valid(p[end]))++end;
        auto k=norm(p+j,n);
        if(function.count(k)||function.count(norm(p+j,end-j)))return;
        keys.insert(k);
        if(!out.empty())out+=' ';
        out+=q.substr(j,end-j);
    });
    return out.empty()?q:out;
}
struct Result{
    Passage v;
    int score=0,bonus=0;
    string token;
    std::unordered_map<string,U> votes;
};
struct Vote {U sum=0,count=0;};
static vector<Result> rank(Search& engine,const string& q){
    const Index& idx=engine.index;
    std::unordered_set<string> keys;
    string content=reduce(q,keys);
    auto matches=engine.run(content,144,128);
    vector<Result> out;
    std::unordered_map<string,Vote> global;
    for(auto x:matches){
        auto& sel=x.choice;
        U p=sel.start,z=p+sel.span,origin=idx.start[x.doc];
        U left=origin+x.begin,right=origin+x.end;
        if(right-left<256){left=origin;x.begin=0;}
        U a=p,b=z;
        while(a>left && a+64>p && !boundary(idx.text[a-1]))--a;
        while(b<right && b<z+64 && !boundary(idx.text[b]))++b;
        U cuts=0;
        for(U i=p;i<z;i++)if(boundary(idx.text[i]))++cuts;
        out.emplace_back();
        auto& r=out.back();
        r.v=x;
        r.score=int(sel.score)-int(std::min(3u,cuts)<<4)-int(sel.span>>2);
        spans(idx.text.data()+a,b-a,[&](U i,U len){
            U offset=a+i;
            if(offset==a && a!=left && valid(idx.text[a-1]))return;
            if(offset+len==b && b<right && valid(idx.text[b]))return;
            string k=norm(idx.text.data()+offset,len);
            if(keys.count(k) || function.count(k))return;
            U slot=addr(idx.text.data()+offset,len);
            U n=idx.head[slot+1]-idx.head[slot];
            if(!n || n>(idx.pos.size()>>9))return;
            U w=floorlog(idx.pos.size())-floorlog(n)-6;
            U gap=offset>=z?offset-z:offset+len<=p?p-offset-len:0;
            U c=idx.text[offset];
            U strength=w+(gap<4?8:gap<16?5:gap<32?2:0)+((c>='A' && c<='Z')||(c>='0'&&c<='9')?4:0);
            if(cuts)strength>>=1;
            strength+=std::min(6u,sel.count<<1);
            r.votes[k]=std::max(strength,r.votes[k]);
        });
        for(auto& it:r.votes){auto& v=global[it.first];v.sum+=it.second;++v.count;}
    }
    for(auto& r:out){
        for(auto& it:r.votes){
            auto& all=global.at(it.first);
            if(all.count<2)continue;
            U others=all.sum-it.second;
            int v=int(it.second+(floorlog(others)<<2)+(std::min(80u,others)>>2));
            if(v>r.bonus || (v==r.bonus && it.first<r.token)){
                r.bonus=v;r.token=it.first;
            }
        }
    }
    return out;
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    Big start=nanos();
    Index idx(argv[1]);idx.load(argv[2]);
    Search engine(idx);
    Big loaded=nanos();
    std::ifstream input(argv[3]);
    std::ofstream out(argv[4]);
    string q;
    while(std::getline(input,q)){
        auto t=nanos(CLOCK_MONOTONIC);
        auto ranked=rank(engine,q);
        std::array<vector<U>,2> orders;
        for(int mode=0;mode<2;mode++){
            auto& ord=orders[mode];
            for(U j=0;j<ranked.size();j++)ord.push_back(j);
            std::stable_sort(ord.begin(),ord.end(),[&](U i,U j){
                auto& a=ranked[i];auto& b=ranked[j];
                return a.score+(mode?a.bonus:0)>b.score+(mode?b.bonus:0);
            });
        }
        Big elapsed=nanos(CLOCK_MONOTONIC)-t;
        out<<elapsed<<' '<<ranked.size()<<' '<<engine.verified<<'\n';
        for(auto& v:ranked){
            auto& x=v.v;
            out<<x.doc<<' '<<x.begin<<' '<<x.end<<' '<<x.choice.score<<' '
               <<x.choice.start-idx.start[x.doc]<<' '<<x.choice.span<<' '<<x.choice.count<<' '
               <<v.score<<' '<<v.bonus<<' '<<(v.token.empty()?"-":v.token)<<'\n';
        }
        for(auto& ord:orders){
            for(U i:ord)out<<i<<' ';
            out<<'\n';
        }
    }
    out.close();
    if(!input.eof() || !out)return 3;
    std::cout<<loaded-start<<' '<<nanos()-loaded<<' '<<peak()<<'\n';
}
