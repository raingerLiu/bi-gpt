#include "fit.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace a07;
static double loss[scale];

static void delay(std::string task,Mode mode) {
    Model32 m;
    m.mode=mode;
    Search search;
    for(std::string split:{"train","eval"}){
        std::ifstream in(task+"."+split,std::ios::binary);
        U hits[2]{},seen[2][256]{};
        double total[2]{};
        bool fit=split=="train";
        for(U i=0;i<(fit?8192:4096);i++){
            Byte r[33];
            if(!in.read((char*)r,33)) throw std::runtime_error("synthetic row");
            State state;
            for(U j=0;j<32;j++) state.push(r[j]);
            if(fit){
                if(mode!=LOCAL) search.observe(m,state,r[32]);
                continue;
            }
            for(U a=0;a<2;a++) {
                U w=a?8:32;
                U p=1,g=1;
                for(U k=0;k<8;k++) {
                    auto h=mode==LAG?state.fixed(m.lag[k],w):state.match(w);
                    U y=(r[32]>>(7-k))&1;
                    U q=predict(m,32768,p,k,h);
                    total[a]+=loss[y?q:scale-q];
                    p=(p<<1)|y;
                    g=(g<<1)|(predict(m,32768,g,k,h)>=32768);
                }
                hits[a]+=Byte(g)==r[32];
                seen[a][Byte(g)]=1;
            }
        }
        if(in.peek()!=EOF) throw std::runtime_error("tail");
        if(fit) search.finish(m);
        else for(U a=0;a<2;a++){
            auto n=std::count(seen[a],seen[a]+256,1u);
            std::cout<<task<<' '<<mode<<' '<<(a?8:32)<<' '<<hits[a]<<' '<<n<<' '<<total[a]/4096<<'\n';
        }
    }
}

// Rotate only the distant prefix. The alternative sees exactly the same
// multiset of bytes. Search directly so no stale state can enter the control.
static Hint rotate(const State& s,U& rng){
    if(s.n<=9) return s.match();
    U far=s.n-8, off=1+(random_word(rng)%(far-1));
    State copy;
    for(U j=0;j<far;j++){
        U k=off+j;
        copy.ring[j]=s.get(s.n-(k<far?k:k-far));
    }
    for(U d=1;d<=8;d++) copy.ring[s.n-d]=s.get(d);
    copy.head=copy.n=s.n;
    for(U d=1;d<s.n;d++){
        U len=0;
        while(len+d<s.n && copy.get(1+len)==copy.get(1+len+d)) ++len;
        copy.runs[d]=len;
    }
    return copy.match();
}

int main(int argc,char** argv){
    std::cout<<std::setprecision(17);
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    if(argc==1) {
        for(auto task:{"assoc","lag","noise"}) for(auto m:{LOCAL,LAG,MATCH}) delay(task,m);
        return 0;
    }
    if(argc!=6) return 2;
    auto base=Model32::load(argv[1]),lag=Model32::load(argv[2]),m=Model32::load(argv[3]),
         more=Model32::load(argv[4]);
    if(base.mode!=LOCAL || lag.mode!=LAG || m.mode!=MATCH || more.mode!=LOCAL ||
       base.tree!=lag.tree || base.tree!=m.tree) return 3;
    std::ifstream eval(argv[5],std::ios::binary);
    if(!eval) return 4;
    State s;
    U n=0,zeros=0,rng=0xFAC307;
    double bits[8]{};
    for(int x=eval.get();x!=EOF;x=eval.get()) {
        if(!x){
            if(++zeros==8){
                if(!n) return 5;
                std::cout<<n;
                for(auto& v:bits) {std::cout<<' '<<v;v=0;}
                std::cout<<'\n';
                zeros=n=0; s=State{};
            }
            continue;
        }
        if(zeros) return 6;
        Hint hints[]={s.match(),s.match(3),s.match(8),s.match(16),rotate(s,rng)};
        U p=1;
        for(U k=0;k<8;k++) {
            U y=(x>>(7-k))&1;
            auto cost=[&](U q){return loss[y?q:scale-q];};
            U q=base.local(s.hist,p);
            bits[0]+=cost(q);
            bits[1]+=cost(predict(lag,q,p,k,s.fixed(lag.lag[k])));
            for(U j=0;j<5;j++) bits[2+j]+=cost(predict(m,q,p,k,hints[j]));
            bits[7]+=cost(more.local(s.hist,p));
            p=(p<<1)|y;
        }
        s.push(x);
        ++n;
    }
    if(n || zeros || eval.bad()) return 7;
}
