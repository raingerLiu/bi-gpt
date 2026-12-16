#include "beam.hpp"
#include <iostream>
using namespace a29;
using std::string;
struct Bound {
    const a29::Model& model;
    MultiMemory m;
    Path child(Path a,Step& z,const Features& near,const Features& far,const Cues& cue,U y){
        U q=z.prob();
        int d=z.skip || m.pos<8?0:clamp(model.pack.part(near,z.p,false)+model.pack.part(far,z.p,true));
        U base=model.odds.apply(q,d);
        U v=model.odds.apply(base,model.adjustment(cue,z.p,z.k));
        U ref=y?base:scale-base;
        a.score+=model.increment(ref,y?v:scale-v);
        a.prior+=model.cost[ref];
        a.bits=(a.bits<<1)|y;
        return a;
    }
    Path actual(const string& s){
        Path a;
        for(unsigned char x:s){
            Step z(model.base,m);
            Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
            Cues cue(m);
            for(U j=8;j;j--){
                U bit=(x>>(j-1))&1;
                a=child(a,z,near,far,cue,bit);
                z.accept(bit);
            }
            m.push(x);
        }
        return a;
    }
    void descend(Path a,Step& z,const Features& near,const Features& far,const Cues& cue,Path& best){
        if(z.k==8){if(a<best)best=a;return;}
        const U k=z.k,p=z.p,s=z.r.surprise;
        for(U y=0;y<(k?2u:1u);y++){
            z.k=k;z.p=p;z.r.surprise=s;
            Path b=child(a,z,near,far,cue,y);
            z.accept(y);
            descend(b,z,near,far,cue,best);
        }
    }
    void evaluate(const string& prompt,const string& target,const string& predicted){
        auto init=[&](){
            m=MultiMemory{};
            for(unsigned char x:prompt)m.push(x);
        };
        init();
        auto result=actual(predicted);
        Path best;
        best.score=I(1)<<50;
        for(U c=0;c<8;c++){
            init();
            auto trial=target;
            for(U j=0;j<3;j++)trial[j]=char((trial[j]&~32)|(((c>>j)&1)<<5));
            auto a=actual(trial);
            Step z(model.base,m);
            Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
            Cues cue(m);
            descend(a,z,near,far,cue,best);
        }
        std::cout<<result.score<<' '<<result.prior<<' '<<result.bits<<' '
                 <<best.score<<' '<<best.prior<<' '<<best.bits<<' '<<int(result<best)<<'\n';
    }
};
int main(int argc,char** argv){
    if(argc!=7)return 2;
    a29::Model model(argv+1,MIX);
    Bound engine{model,{}};
    std::ifstream in(argv[6],std::ios::binary);
    while(in.peek()!=EOF){
        int n=in.get();if(n<1)return 3;
        string prompt(n,0),t(3,0),p(4,0);
        if(!in.read(prompt.data(),n)||!in.read(t.data(),3)||!in.read(p.data(),4))return 4;
        engine.evaluate(prompt,t,p);
    }
}
