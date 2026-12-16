#include "predict.hpp"
#include "tree.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a10;
using a06::tree_detail::Counts;
using a06::tree_detail::unit;

struct Step {
    U idx,lo,hi,depth,op;
    Big gain;
    bool operator<(const Step& other) const {
        return gain==other.gain?idx>other.idx:gain<other.gain;
    }
};

// Preserve the A08 raw learner exactly. Only the candidate set changes.
struct Fit : Extended {
    std::vector<Big> entries;
    std::vector<U> loss;
    std::priority_queue<Step> queue;
    Fit():loss(scale) {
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
            Counts bits[16]{};
            for(U x=0;x<256;x++){
                auto a=histogram[col][x];
                U features=x|(extra?U(code[x])<<8:0);
                if(a.n) for(U v=features;v;v&=v-1) bits[__builtin_ctz(v)].add(a);
            }
            for(U k=0;k<(extra?16u:8u);k++){
                Counts r=bits[k],l=all.minus(r);
                if(r.n<12 || l.n<12) continue;
                Big after=cost(r,posterior(r.y,r.n,q))+cost(l,posterior(l.y,l.n,q));
                Big penalty=((col<3?4:5)+(k>=8))*unit;
                U op=(k>=8?64:0)+8*col+(k&7);
                if(after+penalty+best.gain<before ||
                   (best.gain && after+penalty+best.gain==before && op<best.op)) {
                    best.gain=before-after-penalty;
                    best.op=op;
                }
            }
        }
        if(best.gain) queue.push(best);
    }

    template<U width>
    void init(const std::vector<Byte>& buf,U limit){
        U counts[256]{},pos[256]{};
        auto walk=[&](auto fn){
            U remaining=limit;
            docs(buf,[&](const Byte* s,U n){
                if(n>remaining) throw std::runtime_error("extra targets");
                Big h=0;
                for(U i=0;i<n;i++){
                    fn(h,s[i]);
                    h=((h<<8)|s[i])&mask;
                }
                remaining-=n;
            });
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
        while(!queue.empty() && header_bytes+(extra?256:0)+4*(m.tree.size()+2)<=cap_kib*1024){
            Step c=queue.top();queue.pop();
            auto lo=entries.begin()+c.lo,hi=entries.begin()+c.hi;
            auto cut=lo;
            if(c.op<64){
                cut=std::partition(lo,hi,[&](Big x){return !((x>>(1+c.op))&1);});
            } else {
                U shift=1+(c.op&56),bit=1u<<(c.op&7);
                cut=std::partition(lo,hi,[&](Big x){return !(code[(x>>shift)&255]&bit);});
            }
            U mid=U(cut-entries.begin()),left=m.tree.size(),parent=m.tree[c.idx];
            m.tree[c.idx]=(1u<<31)|(c.op<<24)|left;
            m.tree.resize(left+2);
            offer<width>(left,c.lo,mid,c.depth+1,parent);
            offer<width>(left+1,mid,c.hi,c.depth+1,parent);
        }
    }
};

int main(int argc,char** argv){
    if(argc<6) return 2;
    U kind=std::stoul(argv[2]),seed=std::stoul(argv[3]);
    if(kind>SHARED) return 3;
    auto start=ns();
    auto raw=bytes(argv[1]);
    auto loaded=ns();
    Fit f;
    auto initialized=ns();
    f.extra=kind!=RAW;
    if(f.extra) f.code=Learner(raw).train(Mode(kind),seed);
    auto learned=ns();
    f.init<7>(raw,9*M);
    Big skipped=0;
    for(int j=5;j<argc;j++){
        U cap=std::stoul(argv[j]);
        f.grow<7>(cap);
        auto before=ns();
        f.save(std::string(argv[4])+"."+argv[j]);
        auto after=ns();
        rusage usage{};
        if(getrusage(RUSAGE_SELF,&usage)) return 4;
        std::cout<<cap<<' '<<loaded-start<<' '<<learned-initialized<<' '<<before-learned-skipped+initialized-loaded
                 <<' '<<after-before<<' '<<usage.ru_maxrss<<'\n';
        skipped+=after-before;
    }
}
