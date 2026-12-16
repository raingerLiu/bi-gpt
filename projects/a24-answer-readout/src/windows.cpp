#include "index.hpp"
#include <iostream>
#include <tuple>
using namespace a22;
using std::vector;
using std::string;
struct Term {string word; U first,n,w;};
struct Row {
    U score,source,d,x,y,center;
    bool operator<(const Row& b)const{
        if(score!=b.score)return score>b.score;
        return center<b.center;
    }
};
struct Engine {
    Index index;
    vector<U> ids;
    vector<Term> terms;
    vector<Row> best;
    U examined;
    Engine(char** path):index(path[0]){
        index.load(path[1]);
        ids.resize((index.start.size()-1)*2);
        std::ifstream f(path[2],std::ios::binary);
        if(!f.read((char*)ids.data(),ids.size()*4)||f.peek()!=EOF)throw std::runtime_error("map");
    }
    void prepare(const string& q){
        terms.clear();
        const B* p=(const B*)q.data();
        spans(p,q.size(),[&](U i,U n){
            U slot=addr(p+i,n),lo=index.head[slot],size=index.head[slot+1]-lo;
            if(!size || size>(index.pos.size()>>8) || terms.size()==32)return;
            string s;
            for(U j=0;j<n;j++)s+=char(fold(p[i+j]));
            for(auto& a:terms)if(a.word==s)return;
            terms.push_back({s,lo,size,U(__builtin_clz(size)-__builtin_clz(U(index.pos.size()))-5)});
        });
        std::stable_sort(terms.begin(),terms.end(),[](auto& a,auto& b){return a.n<b.n;});
    }
    void score(U c){
        const B* raw=index.text.data();
        U d=index.doc(c),start=index.start[d],end=index.start[d+1]-8;
        U x=std::max(start,c>=96?c-96:0);
        U y=std::min(end,x+192);
        if(y-x<192 && y-start>=192)x=y-192;
        // Drop partial features at both edges without reaching into adjacent segments.
        while(x>start && x<c && valid(raw[x-1]) && valid(raw[x]))++x;
        while(y<end && y>c && valid(raw[y-1]) && valid(raw[y]))--y;
        U value=0,seen=0;
        spans(raw+x,y-x,[&](U a,U n){
            U at=a+x;
            for(U j=0;j<terms.size();j++){
                auto& t=terms[j];
                if((seen>>j)&1 || t.word.size()!=n || fold(raw[at])!=U(t.word.front()))continue;
                if(!match(raw+at,t.word))continue;
                seen|=1u<<j;
                U gap=at<c?c-at:at-c;
                value+=(t.w<<2)+8+(gap<24?6:gap<48?4:gap<72?2:0);
            }
        });
        Row r{value,ids[2*d],d,x,y,c};
        if(best.size()==8 && !(r<best.back()))return;
        for(auto it=best.begin();it!=best.end();++it)if(it->source==r.source){
            if(!(r<*it))return;
            best.erase(it);
            break;
        }
        best.insert(std::lower_bound(best.begin(),best.end(),r),r);
        if(best.size()>8)best.pop_back();
    }
    void run(const string& q,U bits){
        best.clear();examined=0;
        prepare(q);
        for(U j=0;j<std::min(2u,U(terms.size()));j++){
            auto& t=terms[j];
            U limit=1u<<bits,count=std::min(t.n,limit);
            Big step=std::max(limit,t.n),k=step>>1;
            for(U i=0;i<count;i++,k+=step){
                U p=index.pos[t.first+(k>>bits)];
                ++examined;
                if(match(index.text.data()+p,t.word))score(p);
            }
        }
    }
};
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Big start=nanos();
    Engine e(argv+1);
    std::ifstream in(argv[4]);
    std::ofstream out(argv[5]);
    U bits=std::stoul(argv[6]);
    if(bits>16)return 3;
    Big loaded=nanos();
    string q;
    while(std::getline(in,q)){
        auto t=nanos(CLOCK_MONOTONIC);
        e.run(q,bits);
        out<<nanos(CLOCK_MONOTONIC)-t<<' '<<e.examined<<' '<<e.best.size();
        for(auto& r:e.best)out<<' '<<r.x<<' '<<r.y<<' '<<r.d<<' '<<r.center<<' '<<r.score;
        out<<'\n';
    }
    out.close();
    if(!out||!in.eof())return 4;
    std::cout<<loaded-start<<' '<<nanos()-loaded<<' '<<peak()<<'\n';
}
