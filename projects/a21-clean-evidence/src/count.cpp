// Evaluation only. Each document ends in 8 NULs. No pattern crosses a boundary.
#include <algorithm>
#include <fstream>
#include <vector>
#include <array>
#include <iostream>
#include <string>
#include <tuple>
#include <cstdint>
using U=uint32_t;
using B=uint8_t;
inline U lower(U x){return x>='A'&&x<='Z'?x+32:x;}
inline bool alnum(U x){return (x>='0' && x<='9') || (lower(x)>='a' && lower(x)<='z');}
struct Node {
    std::array<U,128> next{};
    std::vector<U> found;
};
struct Span {
    U a,b;
    bool apart(Span s)const{return a>=s.b || b<=s.a;}
};
struct Trie {
    std::vector<Node> data{1};
    std::vector<U> lengths;
    void add(const std::string& s){
        U i=0;
        for(B x:s){
            if(x>=128 || x==0)throw std::runtime_error("nonascii");
            if(!data[i].next[x]){data[i].next[x]=data.size();data.emplace_back();}
            i=data[i].next[x];
        }
        data[i].found.push_back(lengths.size());
        lengths.push_back(s.size());
    }
    void compile(){
        std::vector<U> queue,links(data.size());
        for(U c:data[0].next)if(c)queue.push_back(c);
        for(size_t i=0;i<queue.size();i++){
            U u=queue[i],f=links[u];
            for(U id:data[f].found)data[u].found.push_back(id);
            for(U x=1;x<128;x++){
                U& c=data[u].next[x];
                if(!c)c=data[f].next[x];
                else{links[c]=data[f].next[x];queue.push_back(c);}
            }
        }
    }
};
using Triple=std::tuple<U,U,U>;
struct Stat {
    U docs=0,bytes=0;
    std::vector<std::array<U,4>> counts;
    std::array<std::array<U,4>,52> facts{};
    std::array<std::vector<Triple>,52> top;
    explicit Stat(U n):counts(n){}
    void show()const{
        std::cout<<docs<<' '<<bytes<<'\n';
        for(auto& row:counts)std::cout<<row[0]<<' '<<row[1]<<' '<<row[2]<<' '<<row[3]<<'\n';
        for(U j=0;j<52;j++){
            for(auto x:facts[j])std::cout<<x<<' ';
            for(auto [length,doc,pos]:top[j])std::cout<<length<<' '<<doc<<' '<<pos<<' ';
            std::cout<<'\n';
        }
    }
};
using List=std::array<std::vector<Span>,3>;
int main(int argc,char** argv){
    if(argc<5)return 2;
    Trie t;
    std::ifstream schema(argv[1]);
    std::string line;
    while(std::getline(schema,line))t.add(line);
    t.compile();
    U n=t.lengths.size();
    std::vector<std::vector<std::pair<U,U>>> targets(n);
    std::ifstream groups(argv[2]);
    U g,role,id;
    while(groups>>g>>role>>id)targets.at(id).emplace_back(g,role);
    std::ifstream f(argv[3],std::ios::binary);
    std::vector<U> ends;
    for(int i=4;i<argc;i++)ends.push_back(std::stoul(argv[i]));
    U level=0,state=0,zeros=0;
    std::vector<B> block(1<<20),doc;
    std::vector<std::array<U,3>> found(n);
    std::array<List,52> occurrences{};
    Stat stat(n);
    auto visit=[&](){
        U size=doc.size();
        for(U i=0;i<size;i++){
            U x=lower(doc[i]);
            state=x<128?t.data[state].next[x]:0;
            for(U k:t.data[state].found){
                U start=i+1-t.lengths[k];
                auto& a=found[k];
                if(start>=a[2]){++a[0];a[2]=i+1;}
                if((start && alnum(doc[start-1])) || (i+1<size && alnum(doc[i+1])))continue;
                ++a[1];
                for(auto [key,slot]:targets[k])occurrences[key][slot].push_back({start,i+1});
            }
        }
        for(U k=0;k<n;k++){
            auto& a=found[k];
            auto& c=stat.counts[k];
            c[0]+=a[0];c[1]+=a[1];c[2]+=!!a[0];c[3]+=!!a[1];
            a={};
        }
        for(U j=0;j<52;j++){
            auto& v=occurrences[j];
            auto& facts=stat.facts[j];
            if(!v[0].empty()){
                ++facts[0];
                if(!v[1].empty()){
                    ++facts[1];
                    if(!v[2].empty()){
                        ++facts[2];
                        Triple best{193,stat.docs,0};
                        for(Span a:v[0])for(Span b:v[1]){
                            if(!a.apart(b) || std::max(a.b,b.b)-std::min(a.a,b.a)>192)continue;
                            for(Span c:v[2]){
                                if(!c.apart(a) || !c.apart(b))continue;
                                U lo=std::min({a.a,b.a,c.a}),hi=std::max({a.b,b.b,c.b});
                                best=std::min(best,Triple{hi-lo,stat.docs,lo});
                            }
                        }
                        if(std::get<0>(best)<=192){
                            ++facts[3];
                            auto& top=stat.top[j];
                            top.push_back(best);
                            std::sort(top.begin(),top.end());
                            if(top.size()>3)top.pop_back();
                        }
                    }
                }
            }
            for(auto& a:v)a.clear();
        }
        state=0;doc.clear();stat.bytes+=size;++stat.docs;
        while(level<ends.size() && stat.docs==ends[level]){stat.show();level++;}
    };
    while(f){
        f.read((char*)block.data(),block.size());
        for(std::streamsize j=0;j<f.gcount();j++){
            B c=block[j];
            if(c){
                if(zeros)return 3;
                doc.push_back(c);
            }else if(++zeros==8){
                if(doc.empty())return 4;
                visit();zeros=0;
            }
        }
    }
    return f.eof() && !zeros && doc.empty() && level==ends.size() && stat.docs==ends.back()?0:5;
}
