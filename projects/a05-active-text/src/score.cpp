#include "learner.hpp"
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <ctime>
using namespace a05;

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    std::ifstream ckpt(argv[1],std::ios::binary|std::ios::ate);
    auto size=ckpt.tellg();
    if (size<0 || size%sizeof(Node) || size/sizeof(Node)<roots) return 3;
    std::vector<Node> nodes(size/sizeof(Node));
    ckpt.seekg(0);
    if (!ckpt.read((char*)nodes.data(),size)) return 4;
    for (U i=0;i<nodes.size();++i) {
        const auto& p=nodes[i];
        if (p.child && (p.child<=i || p.child>=nodes.size()-1 || p.bit>=32)) return 5;
    }
    std::ifstream input(argv[2],std::ios::binary);
    if (!input) return 6;
    std::cout<<std::setprecision(16);
    U state=0, n=0, sep=0, wrong=0;
    double loss=0;
    auto start=clock();
    for (int x=input.get();x!=EOF;x=input.get()) {
        if (x==0) {
            if (++sep==8) {
                if (!n) return 7;
                std::cout<<n<<' '<<loss<<' '<<wrong<<'\n';
                state=n=sep=wrong=0;
                loss=0;
            }
            continue;
        }
        if (sep) return 8;
        for (U j=0;j<8;++j) {
            U y=(x>>(7-j))&1;
            Odds p=predict(nodes,j,state);
            U num=y?p.one:p.total-p.one;
            if (!num || num>=p.total) return 9;
            loss+=std::log2(double(p.total)/num);
            wrong+=((p.one*2>p.total)!=y);
            state=(state<<1)|y;
        }
        ++n;
    }
    if (n || sep || input.bad()) return 10;
    std::cerr<<(clock()-start)*1000000000ULL/CLOCKS_PER_SEC<<'\n';
}
