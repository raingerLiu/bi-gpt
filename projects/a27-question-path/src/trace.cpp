#include "pack.hpp"
#include <array>
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace a18;
using namespace std;
static Pack weights;
static Net nets[2];
static Odds odds;
static double loss[scale];
struct State{
    U q0=0,base=0,q=0,alt=0,word=0,group=0,skip=0;
    array<U,4> keys{};
    array<U,8> addr{};
    array<int,8> raw{},term{};
    int sum=0,delta=0;
    MultiHint h;
};
struct Record{
    vector<State> states;
    U n=0;
    double score=0,unpacked=0;
};
static Record run(const Base& b,string context,const string& answer,ofstream& out){
    MultiMemory m;
    for(unsigned char c:context)m.push(c);
    Record record;
    record.n=answer.size();
    record.states.reserve(answer.size()*8);
    for(unsigned char c:answer){
        Step z(b,m);
        Cue cue[2]={Cue::read(m,false),Cue::read(m,true)};
        Features f[2]={Features(m,cue[0]),Features(m,cue[1])};
        for(U k=0;k<8;k++){
            record.states.emplace_back();
            auto& s=record.states.back();
            U y=(c>>(7-k))&1;
            s.base=z.prob();
            s.q0=z.raw;
            s.h=z.hint;
            s.word=z.a.word;s.group=z.a.group;s.skip=z.skip;
            int full=0;
            if(!z.skip && m.pos>=8){
                s.keys={cue[0].raw,cue[0].word,cue[1].raw,cue[1].word};
                for(U a=0;a<2;a++)for(U j=0;j<4;j++)if(f[a].active[j]){
                    U i=4*a+j,id=f[a].addr(j,z.p);
                    s.addr[i]=id+1;
                    s.raw[i]=nets[a].w[id];
                    full+=scaled(s.raw[i],nets[a].gain[j]);
                    U packed=(weights.w[id]>>(4*a))&15;
                    s.term[i]=scaled(values[packed],weights.gain[i]);
                    s.sum+=s.term[i];
                }
                if(s.sum!=weights.part(f[0],z.p,false)+weights.part(f[1],z.p,true))throw runtime_error("sum");
            }
            s.delta=clamp(s.sum);
            s.q=odds.apply(s.base,s.delta);
            s.alt=odds.apply(s.base,clamp(full));
            record.score+=loss[y?s.q:scale-s.q];
            record.unpacked+=loss[y?s.alt:scale-s.alt];
            Q val=Q(s.q);
            out.write((char*)&val,2);
            z.accept(y);
        }
        m.push(c);
    }
    return record;
}
static bool different(const MultiHint& x,const MultiHint& y){
    if(x.size!=y.size)return true;
    for(U i=0;i<x.size;i++){
        auto a=x.list[i],b=y.list[i];
        if(a.value!=b.value||a.distance!=b.distance||a.length!=b.length)return true;
    }
    return false;
}
static U compare_states(const State& a,const State& b){
    U mask=0;
    for(U j=0;j<4;j++)mask|=U(a.keys[j]!=b.keys[j])<<j;
    for(U j=0;j<8;j++)mask|=U(a.addr[j]!=b.addr[j])<<(4+j/4);
    mask|=U(different(a.h,b.h))<<6;
    mask|=U(a.word!=b.word || a.group!=b.group)<<7;
    mask|=U(a.q0!=b.q0)<<8;
    mask|=U(a.base!=b.base)<<9;
    mask|=U(a.raw!=b.raw)<<10;
    mask|=U(a.term!=b.term)<<11;
    mask|=U(a.sum!=b.sum)<<12;
    mask|=U(a.delta!=b.delta)<<13;
    mask|=U(a.q!=b.q)<<14;
    mask|=U(a.alt!=b.alt)<<15;
    mask|=U(a.skip!=b.skip)<<16;
    if((mask&(3u<<4))==0 && (mask&(15u<<10)))throw runtime_error("address");
    if(!(mask&((1u<<9)|(1u<<13))) && (mask&(1u<<14)))throw runtime_error("probability");
    return mask;
}
int main(int argc,char** argv){
    if(argc!=9)return 2;
    Base base(argv+1);
    weights.load(argv[4]);
    for(U j=0;j<2;++j)nets[j].load(argv[5+j]);
    Pack check;
    check.pack(nets[0],nets[1]);
    if(check.w!=weights.w||!equal(check.gain,check.gain+8,weights.gain))return 3;
    ifstream in(argv[7],ios::binary);
    ofstream out(argv[8],ios::binary);
    for(U j=1;j<scale;j++)loss[j]=16-log2(double(j));
    cout<<setprecision(17);
    while(in.peek()!=EOF){
        string text[4];
        for(auto& x:text){
            int n=in.get();
            if(n<=0)return 4;
            x.resize(n);
            if(!in.read(x.data(),n))return 5;
        }
        Record rec[4];
        for(U j=0;j<4;j++)rec[j]=run(base,text[j/2],text[2+j%2],out);
        U mask=0,first=0,changes=0,initial=0;
        double swap[2]{};
        for(U j=0;j<2;j++){
            auto& x=rec[j].states;auto& y=rec[j+2].states;
            for(U t=0;t<x.size();t++){
                U flags=compare_states(x[t],y[t]);
                mask|=flags;
                if(t<8)first|=flags;
                if(flags&(1u<<14))++changes;
                if((!initial || t+1<initial) && flags&(1u<<14))initial=t+1;
                U v=(Byte(text[2+j][t>>3])>>(7-t%8))&1;
                U r=odds.apply(x[t].base,y[t].delta),s=odds.apply(y[t].base,x[t].delta);
                swap[j]+=j==0?loss[v?r:scale-r]:loss[v?s:scale-s];
            }
        }
        int split=-1,gap=0;
        U at=0;
        for(;at<min(text[2].size(),text[3].size());at++){
            U diff=Byte(text[2][at])^Byte(text[3][at]);
            if(!diff)continue;
            U k=__builtin_clz(diff)-24;
            split=int(8*at+k);
            U bit=(Byte(text[2][at])>>(7-k))&1;
            auto& x=rec[0].states[split];auto& y=rec[2].states[split];
            gap=(int(x.q)-int(y.q))*(bit?1:-1);
            if(x.q!=rec[1].states[split].q || y.q!=rec[3].states[split].q)return 6;
            break;
        }
        cout<<mask<<' '<<first<<' '<<changes<<' '<<initial<<' '<<split<<' '<<gap;
        for(auto& r:rec)cout<<' '<<r.score/r.n;
        for(auto& r:rec)cout<<' '<<r.unpacked/r.n;
        cout<<' '<<swap[0]/rec[0].n<<' '<<swap[1]/rec[3].n<<'\n';
    }
    out.close();
    return !out;
}
