// Recover the exact source strings of all stored slots, comparing raw bytes
// on every occurrence in training, calibration, development and fresh data.
#include "long.hpp"
#include <cstring>
#include <iostream>
using namespace a15;
int main(int argc,char** argv){
    if(argc!=6) return 2;
    Table tab;
    tab.load(argv[1]);
    std::vector<std::array<Byte,11>> source(slots);
    std::vector<U> occurrences(slots);
    for(U file=2;file<6;file++){
        U matches=0,aliases=0;
        docs(bytes(argv[file]),[&](const Byte* p,U n){
            for(U i=11;i<n;i++){
                const Byte* raw=p+i-11;
                Big tail=0,other=0;
                for(U j=4;j<11;j++) tail=(tail<<8)|raw[j];
                for(U j=0;j<4;j++) other=(other<<8)|raw[j];
                auto x=key(tail,other);
                U b=bucket(x);
                if(b>=buckets) continue;
                for(U k=b*4;k<b*4+4;k++){
                    Big w=tab.cells[k];
                    if(w && w>>16==x>>17){
                        matches++;
                        if(file==2 && !occurrences[k]++) std::memcpy(source[k].data(),raw,11);
                        if(!occurrences[k] || std::memcmp(source[k].data(),raw,11)) aliases++;
                    }
                }
            }
        });
        if(file==2) for(U k=0;k<slots;k++) if(tab.cells[k] && occurrences[k]<2) return 3;
        std::cout<<matches<<' '<<aliases<<'\n';
    }
}
