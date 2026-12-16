#include "cue.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a17;

struct Bucket {
    int64_t error=0;
    Big uncertainty=0;
    void add(int e,U v){error+=e;uncertainty+=v;}
    int8_t weight() const {
        // One diagonal Newton step, prior curvature of 2 observations with unit
        // curvature. 46 approximates 32/ln(2). Stored in 1/32 log2-odds.
        Big d=uncertainty+2*scale;
        Big mag=std::min<Big>(96,(Big(std::abs(error))*46+d/2)/d);
        return error<0?-int8_t(mag):int8_t(mag);
    }
};
struct Event {
    Q q;
    Byte y;
    int8_t w[banks];
};

static void calibrate(Net& net,const std::vector<Event>& events,const Odds& odds){
    std::vector<U> cost(scale);
    for(U j=1;j<scale;j++)cost[j]=log_cost(j);
    for(U iter=0;iter<2;iter++) for(U b=0;b<banks;b++){
        Big total[6]{};
        for(auto& e:events){
            if(!e.w[b])continue;
            int base=0;
            for(U j=0;j<banks;j++) if(j!=b)base+=scaled(e.w[j],net.gain[j]);
            for(U k=0;k<6;k++){
                U v=odds.apply(e.q,std::clamp(base+scaled(e.w[b],k),-1024,1024));
                total[k]+=cost[e.y?v:scale-v];
            }
        }
        U best=std::min_element(total,total+6)-total;
        if(total[best]+8*a06::tree_detail::unit<total[net.gain[b]]) net.gain[b]=Byte(best);
    }
}

int main(int argc,char** argv){
    if(argc!=8)return 2;
    Big start=ns();
    Base base(argv+1);
    auto raw=bytes(argv[4]),cal=bytes(argv[5]);
    Odds odds;
    U modes=std::stoul(argv[7]);
    if(modes<1 || modes>2)return 3;
    std::vector<std::vector<Bucket>> bins(modes);
    for(auto& v:bins)v.resize(nweights);
    U total=0;
    Big begin=ns();
    docs(raw,[&](const Byte* p,U n){
        Memory m;
        for(U i=0;i<n;i++){
            Step step(base,m);
            if(i>=8 && !step.skip){
                Features features[]={Features(m,Cue::read(m,true)),Features(m,modes==2?Cue::read(m,false):Cue{})};
                for(U k=0;k<8;k++){
                    U y=(p[i]>>(7-k))&1,q=step.prob();
                    int e=(int(y)<<16)-int(q);
                    U v=(q*(scale-q)+32768)>>16;
                    for(U j=0;j<modes;j++) for(U b=0;b<banks;b++) if(features[j].active[b])
                        bins[j][features[j].addr(b,step.p)].add(e,v);
                    step.accept(y);
                }
            }
            m.push(p[i]);
        }
        total+=n;
    });
    if(total!=64*M)return 4;
    Big fitted=ns();
    std::vector<Net> nets(modes);
    for(U j=0;j<modes;j++){
        for(U k=0;k<nweights;k++)nets[j].w[k]=bins[j][k].weight();
    }
    bins.clear();
    Big quantized=ns();
    std::vector<std::vector<Event>> events(modes);
    for(auto& v:events)v.reserve(8*M);
    total=0;
    docs(cal,[&](const Byte* p,U n){
        Memory m;
        for(U i=0;i<n;i++){
            Step step(base,m);
            if(i>=8 && !step.skip){
                Features f[]={Features(m,Cue::read(m,true)),Features(m,Cue::read(m,false))};
                for(U k=0;k<8;k++){
                    U y=(p[i]>>(7-k))&1,q=step.prob();
                    for(U j=0;j<modes;j++){
                        Event e{Q(q),Byte(y),{}};
                        for(U b=0;b<banks;b++) if(f[j].active[b])
                            e.w[b]=nets[j].w[f[j].addr(b,step.p)];
                        events[j].push_back(e);
                    }
                    step.accept(y);
                }
            }
            m.push(p[i]);
        }
        total+=n;
    });
    if(total!=M)return 5;
    for(U j=0;j<modes;j++) calibrate(nets[j],events[j],odds);
    Big tuned=ns();
    for(U j=0;j<modes;j++)nets[j].write(std::string(argv[6])+(j?".near":".far"));
    Big saved=ns();
    rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage))return 6;
    std::cout<<begin-start<<' '<<fitted-begin<<' '<<quantized-fitted<<' '<<tuned-quantized<<' '
             <<saved-tuned<<' '<<usage.ru_maxrss<<' '<<sizeof(Odds)<<' '<<sizeof(Net)+sizeof(Features);
    for(auto& net:nets){
        for(Byte b:net.gain)std::cout<<' '<<U(b);
        std::cout<<' '<<std::count_if(net.w.begin(),net.w.end(),[](int x){return x!=0;});
    }
    std::cout<<'\n';
}
