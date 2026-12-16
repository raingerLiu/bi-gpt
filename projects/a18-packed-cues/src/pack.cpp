#include "pack.hpp"
#include <iostream>
using namespace a18;
int main(int argc,char** argv){
    if(argc!=4)return 2;
    Big start=ns();
    Net a,b;
    a.load(argv[1]);b.load(argv[2]);
    Pack p;
    p.pack(a,b);
    p.save(argv[3]);
    std::cout<<ns()-start<<' '<<sizeof(Pack)<<' '<<sizeof(values)<<' '<<sizeof(Features)*2<<'\n';
}
