#include "beam.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a29;
int main(int argc,char** argv){
    if(argc!=11)return 2;
    auto t=ns();
    U mode=std::stoul(argv[6]);
    U n=std::stoul(argv[10]);
    if(mode>BOOST || (n!=4 && n!=64))return 3;
    a29::Model model(argv+1,mode);
    std::ifstream input(argv[7],std::ios::binary);
    std::ofstream out(argv[8],std::ios::binary),trace(argv[9],std::ios::binary);
    U total=0;
    auto loaded=ns();
    while(input.peek()!=EOF){
        int length=input.get();
        Byte prompt[256],buf[64];
        if(length<1||!input.read((char*)prompt,length))return 4;
        MultiMemory m;
        for(int j=0;j<length;j++)m.push(prompt[j]);
        auto r=model.search(m,true);
        model.finish(m,r.best.bits,buf,n,0xD459A721u);
        out.write((char*)buf,n);
        I values[]={r.best.score,r.best.prior,r.visits,r.edges};
        out.write((char*)values,sizeof(values));
        trace.write((char*)r.counts.data(),128);
        trace.write((char*)r.live.data(),1024);
        ++total;
    }
    out.close();trace.close();
    if(!out||!trace)return 5;
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r))return 6;
    std::cout<<total<<' '<<loaded-t<<' '<<ns()-loaded<<' '<<r.ru_maxrss<<'\n';
}
