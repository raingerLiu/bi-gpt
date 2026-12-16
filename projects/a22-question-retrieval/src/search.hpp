#pragma once
#include "index.hpp"
#include <queue>

namespace a22 {
struct Term {
    std::string key;
    U lo,hi,weight;
};
struct Hit {
    U pos,term;
    bool operator<(const Hit& b)const{return pos>b.pos;}
};
struct Choice {
    U score=0,span=0,start=0,count=0;
    bool better(const Choice& b)const{
        if(score!=b.score)return score>b.score;
        if(span!=b.span)return span<b.span;
        return start<b.start;
    }
};
struct Passage {
    U doc,begin,end;
    Choice choice;
};
inline U floorlog(U x){return 31-__builtin_clz(x|1);}
struct Search {
    const Index& index;
    std::vector<Term> terms;
    std::vector<Hit> hits;
    std::vector<Passage> options;
    U verified=0,skipped=0;
    explicit Search(const Index& data):index(data){}
    void prepare(const std::string& q){
        verified=skipped=0;terms.clear();
        auto p=(const B*)q.data();
        spans(p,q.size(),[&](U j,U n){
            U h=addr(p+j,n);
            U a=index.head[h],b=index.head[h+1],size=b-a;
            if(!size)return;
            if(size>(index.pos.size()>>8)){++skipped;return;}
            std::string s;
            for(U i=0;i<n;i++)s+=char(fold(p[j+i]));
            if(terms.size()==32)return;
            for(auto& t:terms)if(t.key==s)return;
            U w=floorlog(index.pos.size())-floorlog(size)-5;
            terms.push_back({s,a,b,w});
        });
    }
    void propose(U doc,U width){
        Choice best;
        for(U i=0;i<hits.size();i++){
            U seen=0,count=0,w=0,prev=0,order=0;
            for(U j=i;j<hits.size();j++){
                U id=hits[j].term;
                U span=hits[j].pos-hits[i].pos+terms[id].key.size();
                if(j>i && (!width || span>width))break;
                if(seen&(1u<<id))continue;
                if(count && id==prev+1)++order;
                prev=id;
                seen|=1u<<id;++count;
                w+=terms[id].weight;
                U bonus=count==1?0:span<=32?6:span<=64?4:span<=96?2:0;
                Choice item{(w<<2)+(count<<3)+order+order+bonus,span,hits[i].pos,count};
                if(item.better(best))best=item;
                if(count==terms.size())break;
            }
        }
        U left=index.start[doc],right=index.start[doc+1]-8;
        U mid=best.start+(best.span>>1);
        U start=std::max(left,mid>128?mid-128:0u);
        U end=std::min(right,start+256);
        if(end<start+256 && end-left>256)start=end-256;
        options.push_back({doc,start-left,end-left,best});
    }
    std::vector<Passage> run(const std::string& q,U width,U top){
        prepare(q);
        options.clear();hits.clear();
        std::priority_queue<Hit> heap;
        auto next=[&](U k){
            auto& term=terms[k];
            while(term.lo<term.hi){
                U x=index.pos[term.lo++];
                if(match(index.text.data()+x,term.key)){heap.push({x,k});break;}
            }
        };
        for(U k=0;k<terms.size();k++)next(k);
        U doc=0;
        while(!heap.empty()){
            auto h=heap.top();heap.pop();++verified;
            U d=index.doc(h.pos);
            if(!hits.empty() && doc!=d){propose(doc,width);hits.clear();}
            doc=d;
            hits.push_back(h);
            next(h.term);
        }
        if(!hits.empty())propose(doc,width);
        auto better=[](const Passage& a,const Passage& b){return a.choice.better(b.choice);};
        std::vector<Passage> out;
        std::vector<std::string> fingerprints;
        std::make_heap(options.begin(),options.end(),[&](const auto& a,const auto& b){return better(b,a);});
        while(out.size()<top && !options.empty()){
            std::pop_heap(options.begin(),options.end(),[&](const auto& a,const auto& b){return better(b,a);});
            auto r=options.back();options.pop_back();
            U offset=index.start[r.doc],mid=r.choice.start+(r.choice.span>>1);
            std::string fp;
            for(U i=std::max(offset+r.begin,mid>48?mid-48:0u);i<std::min(offset+r.end,mid+48);i++)
                if(valid(index.text[i]))fp+=char(fold(index.text[i]));
            if(std::find(fingerprints.begin(),fingerprints.end(),fp)==fingerprints.end()){
                out.push_back(r);
                fingerprints.push_back(fp);
            }
        }
        return out;
    }
};
}
