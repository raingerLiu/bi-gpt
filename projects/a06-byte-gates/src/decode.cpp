#include "model.hpp"
#include <array>
#include <set>
#include <ctime>
#include <iostream>
using namespace a06;

static Big timer() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC,&t)) throw std::runtime_error("timer");
    return Big(t.tv_sec)*1000000000+t.tv_nsec;
}

int main(int argc,char** argv) {
    if(argc!=4) return 2;
    auto model=Model::load(argv[1]);
    U initial=load_train(argv[2]).front().hist;
    bool sample=std::string(argv[3])=="sample";
    constexpr size_t count=32768;
    std::array<uint8_t,count> output{};
    Big check=0;
    std::cout<<"{\"wall_ns\":[";
    for(U trial=0;trial<6;trial++) {
        U hist=initial,rng=0xD459A721;
        auto start=timer();
        for(auto& dst:output) {
            U r=1;
            for(U i=0;i<8;i++) {
                U threshold=32767;
                if (sample) {
                    rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
                    threshold=rng>>16;
                }
                r=(r<<1) | U(model.predict(hist,r)>threshold);
            }
            dst=uint8_t(r);
            hist=next_hist(hist,dst);
        }
        auto elapsed=timer()-start;
        Big hash=0;
        for (auto c:output) hash=(hash ^ c)*1099511628211ULL;
        if (trial) {
            if (check!=hash) throw std::runtime_error("unstable decode");
            if (trial>1) std::cout<<',';
            std::cout<<elapsed;
        }
        check=hash;
    }
    std::set<U> distinct;
    std::set<Big> chunks;
    Big window=0;
    for(U i=0;i<count;i++) {
        distinct.insert(output[i]);window=(window<<8)|output[i];
        if(i>=7) chunks.insert(window);
    }
    std::cout<<"],\"count\":"<<count<<",\"hash\":\""<<check
             <<"\",\"distinct\":"<<distinct.size()<<",\"unique_8grams\":"<<chunks.size()<<"}\n";
}
