#include "read.hpp"
#include <iostream>
#include <ctime>
using namespace a19;
static uint64_t ns(){
    timespec t{};
    if(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t))throw std::runtime_error("time");
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    Net model;
    model.load(argv[1]);
    std::ifstream f(argv[2],std::ios::binary);
    std::vector<std::string> prompts;
    while(f.peek()!=EOF){
        U n=f.get();
        if(!n || n>255)return 3;
        prompts.emplace_back(n,' ');
        if(!f.read(prompts.back().data(),n))return 4;
    }
    U rounds=std::stoul(argv[4]);
    std::vector<U> selected(prompts.size());
    std::vector<Row> rows(prompts.size());
    uint64_t start=ns(),checksum=0;
    for(U j=0;j<rounds;j++)for(size_t i=0;i<prompts.size();i++){
        auto& q=prompts[i];
        U k=model.locate((const Byte*)q.data(),q.size(),rows[i]);
        selected[i]=k;
        checksum+=k^rows[i][0];
    }
    uint64_t elapsed=ns()-start;
    std::ofstream dst(argv[3],std::ios::binary);
    for(size_t i=0;i<prompts.size();i++){
        std::string s=selected[i]?answer(rows[i]):"";
        dst.write((char*)&selected[i],4);
        dst.put(char(s.size()));dst.write(s.data(),s.size());
    }
    dst.close();
    if(!dst)return 5;
    std::cout<<elapsed<<' '<<prompts.size()<<' '<<checksum<<'\n';
}
