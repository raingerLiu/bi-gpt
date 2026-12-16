#include "beam.hpp"
#include <iostream>
using namespace a29;
int main(int argc,char** argv){
    if(argc!=9)return 2;
    a29::Model model(argv+1,MIX);
    std::ifstream input(argv[6],std::ios::binary);
    std::vector<std::string> requests;
    while(input.peek()!=EOF){
        int n=input.get();
        if(n<=0)return 3;
        std::string s(n,' ');
        if(!input.read(s.data(),n))return 4;
        requests.push_back(s);
    }
    bool short_form=std::string(argv[7])=="short";
    if(requests.empty())return 5;
    for(U trial=0;trial<4;trial++){
        U n=trial?10000000:32768,per=short_form?64:n;
        std::vector<Byte> text(n);
        Big expanded=0,edges=0;
        U j=0;
        auto t=ns(CLOCK_MONOTONIC);
        for(U off=0;off<n;off+=per){
            MultiMemory m;
            for(unsigned char x:requests[j])m.push(x);
            if(++j==requests.size())j=0;
            auto r=model.search(m,false);
            expanded+=r.visits;edges+=r.edges;
            model.finish(m,r.best.bits,text.data()+off,per,0xD459A721u);
        }
        auto duration=ns(CLOCK_MONOTONIC)-t;
        std::cout<<duration<<' '<<expanded<<' '<<edges<<std::endl;
        std::ofstream out(std::string(argv[8])+std::to_string(trial),std::ios::binary);
        out.write((char*)text.data(),n);
        out.close();if(!out)return 6;
    }
}
