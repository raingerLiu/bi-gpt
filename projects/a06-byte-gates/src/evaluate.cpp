#include "model.hpp"
#include <array>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <ctime>
using namespace a06;

// Only the independent evaluator computes logarithms.
int main(int argc,char** argv) {
    if (argc!=3) return 2;
    auto m=Model::load(argv[1]);
    std::ifstream eval(argv[2],std::ios::binary);
    if(!eval) return 3;
    std::array<double,scale> loss{};
    for(U i=1;i<scale;i++) loss[i]=16-std::log2(double(i));
    std::cout<<std::setprecision(17);
    double bits=0;
    U n=0,zeros=0,hist=0,wrong=0;
    auto start=clock();
    for(int x=eval.get(); x!=EOF;x=eval.get()) {
        if (x==0) {
            if (++zeros==8) {
                if(!n) return 4;
                std::cout<<n<<' '<<bits<<' '<<wrong<<'\n';
                zeros=n=hist=wrong=0;bits=0;
            }
            continue;
        }
        if (zeros) return 5;
        U prefix=1;
        for (U k=8;k;--k) {
            U y=(x>>(k-1))&1;
            U prob=m.predict(hist,prefix);
            if (!prob) return 6;
            bits+=loss[y?prob:scale-prob];
            wrong+=(prob>=(scale>>1))!=y;
            prefix=(prefix<<1)|y;
        }
        hist=next_hist(hist,x);
        ++n;
    }
    if (n || zeros || eval.bad()) return 7;
    std::cerr<<(clock()-start)*1000000000ULL/CLOCKS_PER_SEC<<'\n';
}
