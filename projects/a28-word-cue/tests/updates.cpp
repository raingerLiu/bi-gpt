// Rebuild A28 tables by tracking spans left to right. No A28 model or predictor headers.
#include "cue.hpp"
#include <iostream>
using namespace a17;
namespace {
constexpr U capacity28=1u<<23;
constexpr Big fingerprint=(Big(1)<<42)-1;
struct Sum {
    int64_t err=0;
    Big curvature=0,id=0;
    U count=0,length=0;
};
Big scramble(Big a){
    a^=a>>31;a*=2097153;a^=a>>22;a*=8193;a^=a>>25;
    a*=17;a^=a>>19;a*=4097;a^=a>>28;a*=131073;a^=a>>27;return a;
}
Big term(const Byte* x,U from,U to){
    Big a=1;
    while(to>from)a=(a*33)^(x[--to]|32);
    return a?a:1;
}
template<class F>void visit(char* file,char* trace,bool cap,F callback){
    std::ifstream log(trace,std::ios::binary);
    docs(bytes(file),[&](auto p,U n){
        std::vector<Q> probs(n*8);
        if(!log.read((char*)probs.data(),probs.size()*2))throw std::runtime_error("probabilities");
        U begin=0,upper=0,last=0;
        Big key=0,near=0;
        for(U i=0;i<n;i++){
            U len=i-begin;
            if(len<=3 && upper && i-upper<64){
                U pre=1;
                for(U j=i;j>begin;)pre=pre*32+(p[--j]&31);
                Big part=scramble(cap?key:near)^(Big(pre)<<6);
                U hi=(p[i]+256)/32;
                if(hi==10 || hi==11){
                    U known=1;
                    for(U k=3;k<8;k++){
                        U bit=(p[i]>>(7-k))&1;
                        Big hash=scramble(part^known);
                        callback(hash,probs[i*8+k],bit,len);
                        known=known*2+bit;
                    }
                }
            }
            if(letter(p[i]))continue;
            if(begin && len>=3 && len<=24){
                near=term(p,begin,i);
                if(p[begin]<'a'){upper=begin;key=near;}
                last=begin;
            }
            begin=i+1;
            if(last<upper)throw std::runtime_error("order");
        }
    });
    if(log.peek()!=EOF)throw std::runtime_error("length");
}
U bucket(Big h){return U(h%4194304)*2;}
void audit(int m,char** path,Odds& odds){
    std::vector<Big> table(capacity28);
    Big events=0,dropped=0;
    {
        std::vector<Sum> a(capacity28);
        visit(path[0],path[1],m==0,[&](Big h,U q,U y,U n){
            ++events;
            U i=bucket(h);
            if(a[i].count && a[i].id!=h)++i;
            if(a[i].count && a[i].id!=h){++dropped;return;}
            auto& b=a[i];
            b.id=h;b.length=n;++b.count;
            b.err+=int64_t(y)*65536-q;
            b.curvature+=(Big(q)*(65536-q)+32768)/65536;
        });
        for(U i=0;i<a.size();i++){
            auto& b=a[i];
            if(!b.count)continue;
            Big d=b.curvature+262144;
            int step=int(std::min<Big>(96,(92*Big(std::abs(b.err))+d)/(2*d)));
            U g=5*b.length+(b.count>1)+(b.count>3)+(b.count>15)+(b.count>63);
            table[i]=(b.id>>22)+(Big(1)<<42)+(Big(g)<<48)+(Big(96+(b.err<0?-step:step))<<56);
        }
    }
    Big total[20][6]{};
    std::vector<U> cost(scale);
    for(U k=1;k<scale;k++)cost[k]=log_cost(k);
    visit(path[2],path[3],m==0,[&](Big h,U q,U y,U){
        for(U i=bucket(h);i<bucket(h)+2;i++){
            auto v=table[i];
            if(!v || (v&fingerprint)!=h>>22)continue;
            for(int j=0;j<=5;j++){
                int step=j?(int(v>>56)-96)*(1<<j):0;
                U r=odds.apply(q,std::clamp(step,-1024,1024));
                total[(v>>48)&255][j]+=cost[y?r:scale-r];
            }
            break;
        }
    });
    std::ifstream f(path[4+m],std::ios::binary);
    U used=0;
    for(Big v:table){
        Big w;
        if(!f.read((char*)&w,8)||v!=w)throw std::runtime_error("slot");
        used+=!!v;
    }
    for(auto& row:total){
        U best=0;
        for(U i=1;i<=5;i++)if(row[i]<row[best])best=i;
        if(row[best]+8*a06::tree_detail::unit>=row[0])best=0;
        if(f.get()!=int(best))throw std::runtime_error("gain");
    }
    if(f.peek()!=EOF)throw std::runtime_error("EOF");
    std::cout<<events<<' '<<dropped<<' '<<used<<' '<<table.size()<<'\n';
}
}
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Odds odds;
    for(int i=0;i<2;i++)audit(i,argv+1,odds);
}
