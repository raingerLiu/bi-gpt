#include "model.hpp"
#include "tree.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a08;
using a06::tree_detail::Counts;
using a06::tree_detail::unit;

struct Step {
    U idx,lo,hi,depth,op;
    Big gain;
    bool operator<(const Step& other) const {
        return gain==other.gain?idx>other.idx:gain<other.gain;
    }
};

struct Fit {
    Model m;
    std::vector<Big> entries;
    std::vector<U> loss;
    std::priority_queue<Step> queue;
    explicit Fit(U window):m{window,std::vector<U>(256)},loss(scale) {
        for(U i=1;i<scale;i++) loss[i]=a06::tree_detail::log_cost(i);
    }
    Big cost(Counts a,U q) const {
        return Big(loss[q])*a.y+Big(loss[scale-q])*(a.n-a.y);
    }

    template<U width>
    void offer(U idx,U lo,U hi,U depth,U parent=0) {
        Counts all{0,hi-lo};
        Counts histogram[width][256]{};
        for(U j=lo;j<hi;j++){
            Big e=entries[j];
            U y=e&1;
            all.y+=y;
            for(U col=0;col<width;col++){
                auto& a=histogram[col][(e>>(1+8*col))&255];
                ++a.n; a.y+=y;
            }
        }
        U q=parent?posterior(all.y,all.n,parent):prior(all.y,all.n);
        m.tree[idx]=q;
        if(all.n<24 || !all.y || all.n==all.y || depth>=24) return;
        Big before=cost(all,q);
        Step best{idx,lo,hi,depth,0,0};
        for(U col=0;col<width;col++){
            Counts bits[8]{};
            for(U x=1;x<256;x++){
                auto a=histogram[col][x];
                if(a.n) for(U v=x;v;v&=v-1) bits[__builtin_ctz(v)].add(a);
            }
            for(U k=0;k<8;k++){
                Counts r=bits[k],l=all.minus(r);
                if(r.n<12 || l.n<12) continue;
                Big after=cost(r,posterior(r.y,r.n,q))+cost(l,posterior(l.y,l.n,q));
                Big penalty=(col<3?4:5)*unit;
                if(after+penalty+best.gain<before) {
                    best.gain=before-after-penalty;
                    best.op=8*col+k;
                }
            }
        }
        if(best.gain) queue.push(best);
    }

    template<U width>
    void init(const std::vector<Byte>& buf,U limit,bool snippets){
        U counts[256]{},pos[256]{};
        auto walk=[&](auto fn){
            U remaining=limit;
            auto feed=[&](const Byte* s,U n,U skip){
                Big h=0;
                for(U i=0;i<n && remaining;i++){
                    auto x=s[i];
                    if(i>=skip) {fn(h,x);--remaining;}
                    h=((h<<8)|x)&mask;
                }
            };
            if(snippets){
                if(buf.size()!=16384*96 || limit!=M) throw std::runtime_error("fragments");
                for(U j=0;j<buf.size();j+=96) feed(buf.data()+j,96,32);
            } else docs(buf,[&](const Byte* p,U n){feed(p,n,0);});
            if(remaining) throw std::runtime_error("short stream");
        };
        walk([&](Big,U x){for(U k=1;k<=8;k++) ++counts[(256+x)>>k];});
        for(U i=1;i<256;i++) pos[i]=pos[i-1]+counts[i-1];
        entries.resize(8*limit);
        walk([&](Big h,U x){
            U p=1;
            for(U j=8;j>0;j--){
                U y=(x>>(j-1))&1;
                entries[pos[p]++]=(h<<1)|y;
                p=(p<<1)|y;
            }
        });
        for(U i=1;i<256;i++) offer<width>(i,pos[i]-counts[i],pos[i],0);
    }
    template<U width>
    void grow(U cap_kib) {
        while(!queue.empty() && header_bytes+4*(m.tree.size()+2)<=cap_kib*1024){
            Step c=queue.top();queue.pop();
            auto cut=std::partition(entries.begin()+c.lo,entries.begin()+c.hi,
                    [&](Big x){return !((x>>(1+c.op))&1);});
            U mid=U(cut-entries.begin()),left=m.tree.size(),parent=m.tree[c.idx];
            m.tree[c.idx]=(1u<<31)|(c.op<<24)|left;
            m.tree.resize(left+2);
            offer<width>(left,c.lo,mid,c.depth+1,parent);
            offer<width>(left+1,mid,c.hi,c.depth+1,parent);
        }
    }
};

int main(int argc,char** argv){
    if(argc<7) return 2;
    U width=std::stoul(argv[2]),mb=std::stoul(argv[3]);
    if((width!=7 && width!=3) || (mb!=1 && mb!=8)) return 3;
    bool snippets=std::string(argv[4])=="short";
    Big start=ns();
    auto input=bytes(argv[1]);
    auto loaded=ns();
    Fit fit(width);
    if(width==3) fit.init<3>(input,mb*M,snippets); else fit.init<7>(input,mb*M,snippets);
    Big skipped=0;
    for(int j=6;j<argc;j++){
        U cap=std::stoul(argv[j]);
        if(width==3) fit.grow<3>(cap); else fit.grow<7>(cap);
        auto before=ns();
        fit.m.save(std::string(argv[5])+"."+argv[j]);
        auto after=ns();
        rusage r{};
        if(getrusage(RUSAGE_SELF,&r)) return 4;
        std::cout<<cap<<' '<<loaded-start<<' '<<before-loaded-skipped<<' '<<after-before<<' '<<r.ru_maxrss<<'\n';
        skipped+=after-before;
    }
}
