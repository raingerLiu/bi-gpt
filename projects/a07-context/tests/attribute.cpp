// Attribute frozen log-loss gains to the longest match BEFORE the label.
// This diagnostic never changes the predictor. Check totals against score.cpp.
#include "context.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a07;

struct Bin {
    Big n=0,copy=0,changed=0;
    double gain=0,hit_gain=0;
};

int main(int argc,char** argv){
    if(argc!=3) return 2;
    auto model=Model32::load(argv[1]);
    if(model.mode!=MATCH) return 3;
    std::ifstream eval(argv[2],std::ios::binary);
    if(!eval) return 4;
    double loss[scale]{};
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    State s;
    Bin bins[7]{};
    for(int x=eval.get();x!=EOF;x=eval.get()){
        if(!x){s=State{};continue;}
        Hint h=s.match();
        Bin& bin=bins[h.candidate?1+(h.offset>>5):0];
        bool copied=h.candidate==256u+x;
        ++bin.n;
        bin.copy+=copied;
        U p=1;
        bool changed=false;
        for(U i=0;i<8;i++){
            U y=(x>>(7-i))&1, q=model.local(s.hist,p);
            U z=predict(model,q,p,i,h);
            changed|=z!=q;
            auto cost=[&](U a){return loss[y?a:scale-a];};
            bin.gain+=cost(q)-cost(z);
            if(copied) bin.hit_gain+=cost(q)-cost(z);
            p=(p<<1)|y;
        }
        bin.changed+=changed;
        s.push(x);
    }
    std::cout<<std::setprecision(17);
    for(auto& b:bins)
        std::cout<<b.n<<' '<<b.copy<<' '<<b.changed<<' '<<b.gain<<' '<<b.hit_gain<<'\n';
}
