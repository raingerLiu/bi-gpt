#pragma once
#include "link.hpp"
#include "utf8.hpp"
#include <tuple>

namespace a29 {
using namespace link28;
enum Mode : U {BASE, PLAIN, MIX, GAIN, RECENT, WRONG, BOOST};
constexpr U limit=8;
using I=int64_t;
struct Path {
    I score=0,prior=0;
    U bits=0,channel=0,shock=0,pending=0,special=4;
    bool operator<(const Path& b)const{
        return std::tie(score,prior,bits)<std::tie(b.score,b.prior,b.bits);
    }
};
struct Frame {
    Big h;
    bool skip;
    MultiHint hint;
    Proposal proposal;
    Features near,far;
    Cues cue;
    Frame(const Base& b,const MultiMemory& m):
        h(m.h),skip(repeated(m)),hint(skip?MultiHint{}:m.read()),
        proposal(skip?Proposal{}:b.table.lookup(m,hint,11)),
        near(m,Cue::read(m,false)),far(m,Cue::read(m,true)),cue(m){}
};
struct Result {
    Path best;
    U visits=0,edges=0;
    std::array<U,32> counts{};
    std::array<U,256> live{};
};
struct Model {
    Base base;
    Odds odds;
    Pack pack;
    Model28 link;
    U mode;
    std::array<U,scale> cost{};
    explicit Model(char** paths,U m):base(paths),mode(m){
        pack.load(paths[3]);
        link.load(paths[4]);
        for(U q=1;q<scale;q++)cost[q]=log_cost(q);
    }
    int adjustment(const Cues& cue,U p,U k)const{
        if(mode==BASE||!cue.active(p,k))return 0;
        int d=link.delta(link.find(cue.key(mode!=RECENT,p,k)));
        return mode==BOOST?clamp(scaled(d,3)):d;
    }
    I increment(U old,U val)const{
        I b=cost[old],n=cost[val];
        if(mode==BASE)return b;
        if(mode==GAIN)return n-b;
        if(mode==PLAIN||mode==BOOST)return n;
        return b+8*(n-b);
    }
    // Prompt length <=255. Rewind only the index heads touched by the <=3 generated
    // bytes. The link and ring entries above the prompt are overwritten before use.
    Frame frame(MultiMemory& m,U path,U bytes)const{
        Big h=m.h;
        U pos=m.pos;
        U head[3],prev[3];
        for(U j=0;j<bytes;j++){
            head[j]=m.slot();prev[j]=m.head[head[j]];
            m.push(Byte(path>>(8*(bytes-1-j))));
        }
        Frame f(base,m);
        m.h=h;m.pos=pos;
        for(U j=bytes;j;j--)m.head[head[j-1]]=prev[j-1];
        return f;
    }
    Result search(MultiMemory& m,bool trace)const{
        if(m.pos>255)throw std::runtime_error("prompt");
        Result out;
        Utf8 syntax;
        std::array<Path,limit> beam{};
        std::array<Path,2*limit> next{};
        U width=1;
        std::vector<Frame> frames;
        frames.reserve(limit);
        for(U t=0;t<4;t++){
            frames.clear();
            for(U i=0;i<width;i++){
                frames.push_back(frame(m,beam[i].bits,t));
                beam[i].channel=i;
                beam[i].shock=0;
            }
            for(U k=0;k<8;k++){
                U n=0;
                out.visits+=width;
                for(U i=0;i<width;i++){
                    const auto& a=beam[i];
                    const auto& f=frames[a.channel];
                    U prefix=(1u<<k)|(a.bits&((1u<<k)-1));
                    U raw=base.tree.prob(f.h,prefix);
                    Separated<true> r(f.hint);
                    r.surprise=a.shock;
                    U q=r.predict(base.gate,prefix,k,raw);
                    q=base.table.predict(f.proposal,prefix,k,q,r.surprise);
                    int z=f.skip||m.pos+t<8?0:clamp(pack.part(f.near,prefix,false)+pack.part(f.far,prefix,true));
                    U old=odds.apply(q,z);
                    U val=odds.apply(old,adjustment(f.cue,prefix,k));
                    syntax.pending=a.pending;syntax.continuation=a.special;
                    U legal=syntax.choices[syntax.state(4-t)][prefix];
                    for(U y=0;y<2;y++)if((legal>>y)&1){
                        Path b=a;
                        U ref=y?old:scale-old;
                        b.score+=increment(ref,y?val:scale-val);
                        b.prior+=cost[ref];
                        b.bits=(a.bits<<1)|y;
                        U mass=y?raw:scale-raw;
                        b.shock+=(mass<32768)+(mass<16384)+(mass<8192)+(mass<4096);
                        next[n++]=b;
                    }
                }
                out.edges+=n;
                width=std::min(limit,n);
                if(!width)throw std::runtime_error("empty");
                std::partial_sort(next.begin(),next.begin()+width,next.begin()+n);
                U idx=8*t+k;
                out.counts[idx]=width;
                for(U j=0;j<width;j++){
                    Path& a=beam[j];
                    a=next[j];
                    if(k==7){
                        syntax.pending=a.pending;syntax.continuation=a.special;
                        syntax.accept(Byte(a.bits));
                        a.pending=syntax.pending;a.special=syntax.continuation;
                    }
                    if(trace)out.live[idx*limit+j]=a.bits;
                }
            }
        }
        out.best=beam[0];
        if(out.best.pending)throw std::runtime_error("utf8");
        return out;
    }
    void finish(MultiMemory& mem,U prefix,Byte* buf,U length,U seed)const{
        for(U i=0;i<4;i++)mem.push(buf[i]=Byte(prefix>>(24-8*i)));
        Utf8 syntax;
        for(U i=4;i<length;i++){
            Step z(base,mem);
            Features near(mem,Cue::read(mem,false)),far(mem,Cue::read(mem,true));
            Cues c(mem);
            U idx=syntax.state(length-i);
            for(U k=0;k<8;k++){
                int d=z.skip||mem.pos<8?0:clamp(pack.part(near,z.p,false)+pack.part(far,z.p,true));
                U q=odds.apply(z.prob(),d);
                q=odds.apply(q,adjustment(c,z.p,k));
                seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
                U y=q>(seed>>16);
                if(!(syntax.choices[idx][z.p]&(1u<<y)))y^=1;
                z.accept(y);
            }
            syntax.accept(buf[i]=Byte(z.p));
            mem.push(buf[i]);
        }
        if(syntax.pending)throw std::runtime_error("unfinished");
    }
};
}
