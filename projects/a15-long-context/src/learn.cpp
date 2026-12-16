#include "long.hpp"
#include "tree.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a15;
using a06::tree_detail::unit;

static void radix(std::vector<Big>& a){
    std::vector<Big> b(a.size());
    for(U k=0;k<64;k+=16){
        std::vector<U> pos(65536);
        for(Big x:a) ++pos[(x>>k)&65535];
        U acc=0;
        for(auto& j:pos){U n=j;j=acc;acc+=n;}
        for(Big x:a) b[pos[(x>>k)&65535]++]=x;
        a.swap(b);
    }
}
static void learn(Table& tab,U width,const std::string& path){
    std::vector<Big> a;
    a.reserve(64*M);
    docs(bytes(path),[&](const Byte* p,U n){
        Big h=0;
        U older=0;
        for(U i=0;i<n;i++){
            if(i>=width) a.push_back((key(h,older)<<8)|p[i]);
            if(width==11) older=(older<<8)|Byte(h>>48);
            h=(h<<8)|p[i];
        }
    });
    radix(a);
    U unique=0;
    std::vector<U> ranks(slots);
    for(U i=0;i<a.size();){
        U begin=i,winner=0,mode=0;
        Big x=a[i]>>8;
        while(i<a.size() && a[i]>>8==x){
            U start=i;
            Big pair=a[i++];
            while(i<a.size() && a[i]==pair) ++i;
            if(i-start>mode){mode=i-start;winner=pair&255;}
        }
        ++unique;
        U n=i-begin,j=bucket(x);
        if(j>=buckets || mode<2) continue;
        U support=(n>=4)+(n>=16)+(n>=64);
        U purity=0;
        for(U threshold:{4u,8u,10u,12u,14u,15u,16u}) purity+=mode*16>=threshold*n;
        U meta=(purity<<2)|support;
        U priority=U(Big(mode)*mode*16/n);
        Big w=((x>>17)<<16)|(meta<<8)|winner;
        for(U k=j<<2;k<(j<<2)+4;k++) if(priority>ranks[k]){
            std::swap(priority,ranks[k]);
            std::swap(w,tab.cells[k]);
        }
    }
    std::cout<<unique<<' '<<std::count_if(ranks.begin(),ranks.end(),[](U x){return x!=0;})<<' ';
}
static void shuffle(Table& tab){
    U rng=150005;
    std::vector<U> used;
    for(U i=0;i<slots;i++) if(tab.cells[i]){
        used.push_back(i);
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
        U j=used[rng%used.size()];
        Big d=(tab.cells[i]^tab.cells[j])&255;
        tab.cells[i]^=d;
        tab.cells[j]^=d;
    }
}
struct Costs {
    Big loss[16]{};
    U pick(U parent) const {
        U a=std::min_element(loss,loss+16)-loss;
        return loss[a]+8*unit<loss[parent]?a:parent;
    }
};
static void calibrate(Table& tab,U width,const Model& tree,const Gate& gate,const std::vector<Byte>& stream){
    std::vector<U> cost(scale);
    for(U i=1;i<scale;i++) cost[i]=a06::tree_detail::log_cost(i);
    std::vector<Costs> counts(actions);
    U found=0;
    docs(stream,[&](const Byte* p,U n){
        Memory mem;
        for(U i=0;i<n;i++){
            auto hint=mem.read();
            auto proposal=tab.lookup(mem,hint,width);
            if(proposal.present()){
                found++;
                Readout r(hint);
                U prefix=1;
                for(U k=0;k<8 && proposal.applies(prefix,k);k++){
                    U q=tree.prob(mem.h,prefix),y=(p[i]>>(7-k))&1;
                    U base=r.predict(gate,prefix,k,q);
                    auto& bin=counts[proposal.address(k,base,r.surprise)];
                    for(U a=0;a<16;a++){
                        U v=adjust(base,proposal.bit(k),a);
                        bin.loss[a]+=cost[y?v:scale-v];
                    }
                    r.accept(y,q);
                    prefix=(prefix<<1)|y;
                }
            }
            mem.push(p[i]);
        }
    });
    std::vector<Byte> prev(1);
    for(U size:{1u,8u,32u,128u,1024u,4096u,actions}){
        std::vector<Byte> next(size);
        U stride=actions/size;
        for(U i=0;i<size;i++){
            Costs bin;
            for(U j=i*stride;j<(i+1)*stride;j++) for(U k=0;k<16;k++) bin.loss[k]+=counts[j].loss[k];
            next[i]=bin.pick(prev[i/(size/prev.size())]);
        }
        prev.swap(next);
    }
    std::copy(prev.begin(),prev.end(),tab.gate.begin());
    std::cout<<found<<' ';
}
int main(int argc,char** argv){
    if(argc!=8) return 2;
    U width=std::stoul(argv[1]);
    if(width!=7 && width!=11) return 3;
    Big start=ns();
    Table tab;
    learn(tab,width,argv[2]);
    Big built=ns();
    auto model=Model::load(argv[3]);
    auto gate=Gate::load(argv[4]);
    auto cal=bytes(argv[5]);
    std::string out=argv[6];
    calibrate(tab,width,model,gate,cal);
    Big trained=ns();
    tab.save(out);
    Big saved=ns();
    if(std::string(argv[7])=="shuffle"){
        shuffle(tab);
        tab.save(out+".wrong");
        calibrate(tab,width,model,gate,cal);
        tab.save(out+".null");
    }
    rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)) return 4;
    std::cout<<built-start<<' '<<trained-built<<' '<<saved-trained<<' '<<ns()-saved<<' '
             <<usage.ru_maxrss<<' '<<sizeof(Table)+sizeof(Proposal)-actions<<'\n';
}
