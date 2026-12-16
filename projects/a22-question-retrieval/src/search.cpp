#include "search.hpp"
#include <iostream>
using namespace a22;
int main(int argc,char** argv){
    if(argc!=7)return 2;
    auto start=nanos();
    Index idx(argv[1]);idx.load(argv[2]);
    Search model(idx);
    auto loaded=nanos();
    std::ifstream questions(argv[3]);
    std::ofstream results(argv[4]);
    U width=std::stoul(argv[5]),top=std::stoul(argv[6]);
    if(width>224 || !top || top>100)return 3;
    std::string q;
    while(std::getline(questions,q)){
        auto t=nanos(CLOCK_MONOTONIC);
        auto v=model.run(q,width,top);
        auto duration=nanos(CLOCK_MONOTONIC)-t;
        results<<duration<<' '<<model.verified<<' '<<model.skipped<<' '<<model.terms.size();
        for(auto& term:model.terms)results<<' '<<term.key<<' '<<term.weight;
        for(auto& x:v)results<<' '<<x.doc<<' '<<x.begin<<' '<<x.end<<' '<<x.choice.score<<' '
            <<x.choice.start-idx.start[x.doc]<<' '<<x.choice.span<<' '<<x.choice.count;
        results<<'\n';
    }
    results.close();
    if(!results || !questions.eof())return 4;
    std::cout<<loaded-start<<' '<<nanos()-loaded<<' '<<peak()<<'\n';
}
