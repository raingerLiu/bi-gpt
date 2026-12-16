#include "learner.hpp"
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <algorithm>
using namespace a05;

static uint64_t clock_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)) throw std::runtime_error("no CPU timer");
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    std::vector<Sample> pool(32768);
    std::ifstream input(argv[1],std::ios::binary);
    if (!input.read((char*)pool.data(),sizeof(Sample)*pool.size()) || input.peek()!=EOF) return 3;
    std::string name=argv[2], path=argv[4];
    if (name!="random" && name!="high" && name!="low") return 4;
    uint64_t budget=std::stoull(argv[3]);
    const bool active=name!="random",high=name=="high";
    U chosen[updates*2]{}, count=0;
    uint64_t score_ns=0,votes=0,best_votes=0,spreads=0,ties=0;
    uint64_t start=clock_ns(),batch_end=start;
    Learner model;
    // Each block visits eight disjoint groups. Selection and training have identical
    // clock boundaries across arms. Only the chosen continuation is given to update().
    while (count<updates*2) {
        if (count<warm) {
            for (U k=0;k<8;++k) {chosen[count]=count;model.update(pool[count++]);}
        } else {
            uint64_t before=clock_ns();
            for (U k=0;k<8;++k) {
                const U base=warm+(count+k-warm)*fan;
                U pick=base;
                if (active) {
                    U best=0, large=0, small=64;
                    for (U j=0;j<fan;++j) {
                        U v=model.disagreement(pool[base+j].visible);
                        votes+=v;
                        if (j==0 || (high ? v>best : v<best)) {pick=base+j;best=v;}
                        large=std::max(v,large);
                        small=std::min(v,small);
                    }
                    best_votes+=best;
                    spreads+=large-small;
                    ties+=large==small;
                }
                chosen[count+k]=pick;
            }
            score_ns+=clock_ns()-before;
            for (U k=0;k<8;++k) model.update(pool[chosen[count++]]);
        }
        batch_end=clock_ns();
        if (budget ? batch_end-start>=budget : count>=updates) break;
    }
    if (budget && batch_end-start<budget) return 5;
    if (path!="-") {
        std::ofstream out(path,std::ios::binary);
        out.write((const char*)model.nodes.data(),model.nodes.size()*sizeof(Node));
        out.close();
        std::ofstream log(path+".ids",std::ios::binary);
        log.write((const char*)chosen,count*sizeof(U));
        log.close();
        if (!out || !log) return 6;
    }
    auto end=clock_ns();
    std::cout<<"{\"train_ns\":"<<batch_end-start<<",\"select_ns\":"<<score_ns
             <<",\"export_ns\":"<<end-batch_end<<",\"updates\":"<<count
             <<",\"nodes\":"<<model.nodes.size()<<",\"pool_votes\":"<<votes
             <<",\"selected_votes\":"<<best_votes<<",\"total_range\":"<<spreads
             <<",\"all_tied\":"<<ties<<"}\n";
}
