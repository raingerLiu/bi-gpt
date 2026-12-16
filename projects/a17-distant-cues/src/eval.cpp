// External measurement. Neither the paired target nor its partner is visible
// to the greedy generator. Float operations only accumulate diagnostic losses.
#include "cue.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <unordered_map>
using namespace a17;
static double bits[scale];
static Odds odds;
static Net farNet,nearNet;
struct Pair {U i,p,j,q;Byte x,y,clean,common;};
static_assert(sizeof(Pair)==20);
struct Record {
    Big h=0;
    Hint hint{};
    Proposal a{};
    bool skip=false;
    U local=0;
    Cue far{},near{};
};
static Record snapshot(const Base& b,const Memory& m){
    bool skip=repeated(m);
    auto hint=skip?Hint{}:m.read();
    return {m.h,hint,skip?Proposal{}:b.table.lookup(m,hint,11),skip,m.pos,
            Cue::read(m,true),Cue::read(m,false)};
}
static void reset(Memory& m,const Byte* p,U n){
    m=Memory{};
    for(U i=0;i<n;i++)m.push(p[i]);
}
static U next(U& q){
    q^=q<<13;q^=q>>17;q^=q<<5;return q;
}
// Uniform permutation within the available remote region. Short prefixes
// retain the same length. Never change the base model's document history here.
static void permute(const Memory& m,Memory& tmp,U& rng){
    tmp.pos=std::min(64u,m.pos);
    for(U i=1;i<=tmp.pos;i++)tmp.ring[tmp.pos-i]=m.previous(i);
    for(U n=tmp.pos;n>12;n--) std::swap(tmp.ring[n-12],tmp.ring[next(rng)%(n-11)]);
}
static U predict(const Base& b,const Record& r,Readout& state,U p,U k,U& raw){
    raw=b.tree.prob(r.h,p);
    return b.table.predict(r.a,p,k,state.predict(b.gate,p,k,raw),state.surprise);
}
static U greedy(const Base& b,const Record& r,const Net* net,const Features& f){
    Readout state(r.hint);
    U p=1;
    for(U k=0;k<8;k++){
        U raw=0,q=predict(b,r,state,p,k,raw);
        U v=net && !r.skip?odds.apply(q,net->delta(f,p)):q;
        U choice=v>=32768;
        p=(p<<1)|choice;
        state.accept(choice,raw);
    }
    return p-256;
}
static double loss(const Base& b,const Record& r,const Net* net,const Features& f,U x){
    Readout state(r.hint);
    U p=1;
    double total=0;
    for(U k=0;k<8;k++){
        U raw=0,q=predict(b,r,state,p,k,raw);
        U v=net && !r.skip?odds.apply(q,net->delta(f,p)):q;
        U y=(x>>(7-k))&1;
        total+=bits[y?v:scale-v];
        p=(p<<1)|y;
        state.accept(y,raw);
    }
    return total;
}
// Index the last fifteen bytes exactly; never use these flags for prediction.
struct Key15 {
    Big a,b;
    explicit Key15(const Byte* p){
        std::memcpy(&a,p-15,8);
        std::memcpy(&b,p-8,8);
    }
    bool operator==(const Key15& z)const{return a==z.a && b==z.b;}
};
struct Hash {
    size_t operator()(const Key15& k)const{return k.a*0x9e3779b97f4a7c15ULL+k.b;}
};

int main(int argc,char** argv){
    if(argc!=11)return 2;
    Base base(argv+1);
    farNet.load(argv[4]);nearNet.load(argv[5]);
    auto corpus=bytes(argv[6]),rawPairs=bytes(argv[7]);
    if(rawPairs.size()%20)return 3;
    std::vector<Pair> pairs(rawPairs.size()/20);
    std::memcpy(pairs.data(),rawPairs.data(),rawPairs.size());
    for(U i=1;i<scale;i++)bits[i]=16-std::log2(double(i));
    std::vector<std::vector<std::pair<U,U>>> picks;
    std::vector<const Byte*> start;
    std::vector<U> lengths;
    docs(corpus,[&](const Byte* p,U n){picks.emplace_back();start.push_back(p);lengths.push_back(n);});
    std::unordered_map<Key15,bool,Hash> known;
    for(U i=0;i<pairs.size();i++){
        auto [j,p,k,q,x,y,clean,common]=pairs[i];
        if(j>=k || k>=start.size() || p<64 || q<64 || p+4>lengths[j] || q+4>lengths[k]
            || start[j][p]!=x || start[k][q]!=y || x==y || std::memcmp(start[j]+p-11,start[k]+q-11,11)
            || !std::memcmp(start[j]+p-64,start[k]+q-64,64))return 4;
        picks[j].push_back({p,2*i});picks[k].push_back({q,2*i+1});
        known.emplace(Key15(start[j]+p),false);known.emplace(Key15(start[k]+q),false);
    }
    docs(bytes(argv[8]),[&](const Byte* p,U n){
        for(U i=15;i<n;i++){
            auto it=known.find(Key15(p+i));
            if(it!=known.end())it->second=true;
        }
    });
    std::ofstream totals(argv[9]),out(argv[10],std::ios::binary);
    totals<<std::setprecision(17);
    std::vector<Record> full(2*pairs.size());
    U rng=170001;
    Memory tmp;
    for(U d=0;d<start.size();d++){
        auto& chosen=picks[d];
        std::sort(chosen.begin(),chosen.end());
        U cursor=0,n=lengths[d];
        Memory mem;
        // order: A16, remote, near, shuffled remote, fixed slice only, letters only.
        double scores[6]{};
        U present=0;
        for(U i=0;i<n;i++){
            if(cursor<chosen.size() && chosen[cursor].first==i){
                full[chosen[cursor++].second]=snapshot(base,mem);
            }
            Step step(base,mem);
            auto cue=Cue::read(mem,true);
            bool active=i>=8 && !step.skip;
            present+=active && cue.word;
            Features far(mem,cue),near(mem,Cue::read(mem,false));
            permute(mem,tmp,rng);
            Features shuffled(mem,Cue::read(tmp,true));
            for(U k=0;k<8;k++){
                U y=(start[d][i]>>(7-k))&1,q=step.prob();
                U p=step.p;
                int shifts[]={0,farNet.delta(far,p),nearNet.delta(near,p),farNet.delta(shuffled,p),
                              farNet.delta(far,p,1),farNet.delta(far,p,14)};
                for(U j=0;j<6;j++){
                    U v=active?odds.apply(q,shifts[j]):q;
                    scores[j]+=bits[y?v:scale-v];
                }
                step.accept(y);
            }
            mem.push(start[d][i]);
        }
        if(cursor!=chosen.size())return 5;
        totals<<n<<' '<<present;
        for(double x:scores)totals<<' '<<x;
        totals<<'\n';
    }
    rng=170002;
    Memory m;
    for(U i=0;i<pairs.size();i++){
        auto z=pairs[i];
        for(U l=0;l<2;l++){
            const Byte* p=start[l?z.j:z.i]+(l?z.q:z.p);
            auto& doc=full[2*i+l];
            reset(m,p-64,64);
            auto cut=snapshot(base,m);
            if(z.clean && cut.hint.length)return 6;
            if(doc.far.raw!=cut.far.raw || doc.far.word!=cut.far.word)return 7;
            permute(m,tmp,rng);
            reset(m,tmp.ring,64);
            auto shuffled=snapshot(base,m);
            reset(m,p-11,11);
            auto local=snapshot(base,m);
            Byte flags=known.at(Key15(p))|(bool(doc.hint.length)<<1)|(bool(cut.hint.length)<<2)|
                       (bool(doc.far.word)<<3)|(bool(doc.skip)<<4);
            out.put(char(flags));
            U x=p[0],y=l?z.x:z.y;
            auto evaluate=[&](const Record& rec,const Net* net,Cue c){
                m.h=rec.h;
                Features f(m,c);
                auto predicted=greedy(base,rec,net,f);
                out.put(char(predicted));
                for(U target:{x,y}){
                    double v=loss(base,rec,net,f,target);
                    out.write((char*)&v,sizeof(v));
                }
            };
            for(const Record* r:{&doc,&cut}){
                evaluate(*r,nullptr,{});
                evaluate(*r,&farNet,r->far);
                evaluate(*r,&nearNet,r->near);
                evaluate(*r,&farNet,full[2*i+1-l].far);
                evaluate(*r,&farNet,shuffled.far);
            }
            evaluate(local,nullptr,{});
            evaluate(local,&farNet,local.far);
            evaluate(local,&nearNet,local.near);
            evaluate(shuffled,nullptr,{});
            evaluate(shuffled,&farNet,shuffled.far);
        }
    }
    totals.close();out.close();
    return totals && out?0:8;
}
