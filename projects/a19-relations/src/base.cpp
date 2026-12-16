#include "pack.hpp"
#include "utf8.hpp"
#include <iostream>
using namespace a18;
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Base b(argv+1);
    Pack packed;
    packed.load(argv[4]);
    Odds odds;
    std::ifstream f(argv[5],std::ios::binary);
    std::ofstream dst(argv[6],std::ios::binary);
    while(f.peek()!=EOF){
        U n=f.get();
        if(!n || n>255)return 3;
        Memory m;
        for(U i=0;i<n;i++){
            int x=f.get();
            if(x<0)return 4;
            m.push(Byte(x));
        }
        Utf8 syntax;
        for(U i=0;i<64;i++){
            Step s(b,m);
            Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
            U state=syntax.state(64-i);
            for(U j=0;j<8;j++){
                U q=s.prob();
                int shift=s.skip || m.pos<8?0:clamp(packed.part(near,s.p,false)+packed.part(far,s.p,true));
                U bit=odds.apply(q,shift)>=32768;
                if(!(syntax.choices[state][s.p]&(1u<<bit)))bit^=1;
                s.accept(bit);
            }
            Byte y=Byte(s.p);
            dst.put(char(y));
            syntax.accept(y);
            m.push(y);
        }
        if(syntax.pending)return 5;
    }
    dst.close();
    return dst?0:6;
}
