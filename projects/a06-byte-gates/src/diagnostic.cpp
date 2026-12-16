#include "model.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a06;
static size_t peak_kib(){
    std::ifstream file("/proc/self/status");
    std::string row;
    while(std::getline(file,row)){
        if(row.compare(0,6,"VmHWM:")==0) return std::stoull(row.substr(6));
    }
    throw std::runtime_error("no VmHWM");
}
int main(int argc,char** argv){
    if(argc!=5) return 2;
    auto rows=load_train(argv[1]);
    Model m;
    m.fit(rows,std::stoul(argv[2]),std::stoul(argv[3]));
    size_t peak=peak_kib();
    m.save(argv[4]);
    auto frozen=Model::load(argv[4]);
    std::vector<double> loss(scale);
    for(U j=1;j<scale;j++) loss[j]=16-std::log2(double(j));
    double sum=0;
    for(auto row:rows){
        U p=1;
        for(U k=8;k>0;k--){
            U y=(row.byte>>(k-1))&1;
            U q=frozen.predict(row.hist,p);
            sum+=loss[y?q:scale-q];
            p=(p<<1)|y;
        }
    }
    std::cout<<std::setprecision(16)<<"{\"fit_bpb\":"<<sum/rows.size()
             <<",\"vmhwm_kib\":"<<peak<<",\"bytes\":"<<m.bytes()<<"}\n";
}
