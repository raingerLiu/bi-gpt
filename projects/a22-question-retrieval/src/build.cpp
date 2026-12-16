#include "index.hpp"
#include <iostream>
using namespace a22;
int main(int argc,char** argv){
    if(argc!=3)return 2;
    auto start=nanos();
    Index index(argv[1]);
    auto read=nanos();
    index.fit();
    auto trained=nanos();
    index.save(argv[2]);
    auto saved=nanos();
    std::cout<<index.text.size()<<' '<<index.start.size()-1<<' '<<index.pos.size()<<' '
             <<read-start<<' '<<trained-read<<' '<<saved-trained<<' '<<peak()<<'\n';
}
