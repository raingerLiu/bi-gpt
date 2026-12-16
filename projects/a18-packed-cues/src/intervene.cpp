#include "pack.hpp"
#include <iostream>
using namespace a18;
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Base base(argv+1);
    Pack pack;
    pack.load(argv[4]);
    Odds odds;
    auto in=bytes(argv[5]);
    std::ofstream out(argv[6],std::ios::binary);
    std::vector<U> words;
    U at=0;
    for(U j=0;j<44;j++){
        U n=in.at(at++),h=1;
        for(U i=0;i<n;i++)h=((h<<5)+h)^in.at(at+n-1-i);
        at+=n;
        words.push_back(h|1);
    }
    while(at<in.size()){
        U n=in.at(at++),length=in.at(at++);
        Memory m;
        for(U i=0;i<n;i++)m.push(in.at(at++));
        for(U i=0;i<length;i++){
            U x=in.at(at++);
            Step s(base,m);
            Features near(m,Cue::read(m,false));
            Cue cue=Cue::read(m,true);
            out.write((char*)&cue.word,4);
            for(U k=0;k<8;k++){
                U v=s.prob(),y=(x>>(7-k))&1;
                int a=pack.part(near,s.p,false);
                for(U j=0;j<=44;j++){
                    Features far(m,{cue.raw,j==44?cue.word:words[j]});
                    U q=odds.apply(v,s.skip?0:clamp(a+pack.part(far,s.p,true)));
                    Q z=y?q:scale-q;
                    out.write((char*)&z,2);
                }
                s.accept(y);
            }
            m.push(x);
        }
    }
    out.close();
    return out?0:3;
}
