#include "../src/model.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
using namespace a06;
int main(int argc,char** argv){
    if (argc!=2) return 2;
    for (U i=1;i<65536;++i) {
        double approx=double(tree_detail::log_cost(i))/tree_detail::unit;
        double error=approx-(16-std::log2(double(i)));
        assert(std::abs(error)<0.000004);
    }
    std::vector<Row> rows;
    for (U v=1;v<=255;v++) for(U i=0;i<128;i++) {
        U label=((v&1)^((v>>1)&1));
        rows.push_back({0x010100|v,1+(label<<7)});
    }
    for(U kind=0;kind<3;kind++){
        Model m;
        m.fit(rows,4096,kind);
        assert(m.bytes()<=4096);
        m.save(argv[1]);
        auto r=Model::load(argv[1]);
        if(kind==1)assert(m.head.sets);
        for (U j=1;j<256;j++){
            if(kind==1)assert((m.predict(j,1)>32767)==bool((j^(j>>1))&1));
            for(U p=1;p<=255;p++) {
                assert(m.predict(j,p)!=0);
                assert(m.predict(j,p)==r.predict(j,p));
            }
        }
        if(kind==1){
            std::reverse(rows.begin(),rows.end());
            Model alt;alt.fit(rows,4096,kind);
            assert(alt.head.sets==m.head.sets);
            for(U j=1;j<256;j++)assert(alt.predict(j,1)==r.predict(j,1));
        }
    }
    std::remove(argv[1]);
    puts("PASS 65535 fixed log costs, XOR byte predicate, budget and reload");
}
