#include "fit.hpp"
#include <iostream>
using namespace a07;
int main(int argc,char** argv) {
    if(argc!=4 && argc!=7) return 2;
    Model32 m;
    U mode=std::stoul(argv[1]);
    if(mode>MATCH || (argc==7 && mode!=LOCAL)) return 3;
    m.mode=Mode(mode);
    Big t=ns();
    std::vector<Row> rows;
    for(int i=3;i<argc;i++) {
        auto data=load_train(argv[i]);
        rows.insert(rows.end(),data.begin(),data.end());
    }
    auto prep=ns();
    auto tree=fit_tree(rows,16+32714*8,false);
    for(auto& node:tree.nodes)
        m.tree.push_back(node.child? (1u<<31)|(U(node.op)<<24)|node.child:node.payload);
    auto fitted=ns();
    if(mode!=LOCAL) {
        std::ifstream f(argv[3],std::ios::binary);
        Search search;
        for(U i=0;i<4096;i++){
            Byte piece[96];
            if(!f.read((char*)piece,96)) return 4;
            State state;
            for(U j=0;j<96;j++) {
                if(j>=32) search.observe(m,state,piece[j]);
                state.push(piece[j]);
            }
        }
        search.finish(m);
    }
    auto trained=ns();
    m.save(argv[2]);
    auto done=ns();
    std::cout<<prep-t<<' '<<fitted-prep<<' '<<trained-fitted<<' '<<done-trained<<'\n';
}
