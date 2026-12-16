#include "model.hpp"
#include <sys/resource.h>
#include <ctime>
#include <iostream>
using namespace a06;

static Big ns() {
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)) throw std::runtime_error("CPU");
    return Big(t.tv_sec)*1000000000+t.tv_nsec;
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    U budget=std::stoul(argv[2])*1024, kind=std::stoul(argv[3]);
    if (budget>262144 || budget<4096 || kind>2) return 3;
    Big start=ns();
    const auto rows=load_train(argv[1]);
    Big prep=ns();
    Model m;
    m.fit(rows,budget,kind);
    auto fitted=ns();
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)) return 4;
    m.save(argv[4]);
    auto saved=ns();
    auto frozen=Model::load(argv[4]);
    U hist=0;
    for (U r=1;r<=255;r++) {
        hist=next_hist(hist,r);
        if (m.predict(hist,r)!=frozen.predict(hist,r)) return 5;
    }
    std::cout<<"{\"bytes\":"<<m.bytes()<<",\"records\":"<<m.head.length
             <<",\"sets\":"<<m.head.sets<<",\"rss_kib\":"<<usage.ru_maxrss
             <<",\"input_ns\":"<<(prep-start)<<",\"fit_ns\":"<<(fitted-prep)
             <<",\"export_ns\":"<<(saved-fitted)<<"}\n";
}
