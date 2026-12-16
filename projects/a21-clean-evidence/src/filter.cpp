// Match raw bytes; a compact trie verifies every byte of each prefix.
// Output one flag byte per document (exact 16, folded 16, full short).
#include <array>
#include <cstdint>
#include <string>
#include <fstream>
#include <vector>
#include <iostream>
using U=uint32_t;
using B=uint8_t;
struct Node {
    std::array<U,128> next{};
    U result=0;
};
inline U lower(U x){return x>='A'&&x<='Z'?x+32:x;}
struct Trie {
    std::vector<Node> t{1};
    void insert(std::string s,U bit){
        U u=0;
        for(B x:s){
            if(x>=128 || !x)throw std::runtime_error("ASCII pattern");
            if(!t[u].next[x]){t[u].next[x]=t.size();t.emplace_back();}
            u=t[u].next[x];
        }
        t[u].result|=bit;
    }
    void close(){
        std::vector<U> queue;
        for(U c:t[0].next)if(c)queue.push_back(c);
        std::vector<U> fallback(t.size());
        for(size_t i=0;i<queue.size();i++){
            U u=queue[i],f=fallback[u];
            t[u].result|=t[f].result;
            for(U x=1;x<128;x++){
                U& c=t[u].next[x];
                if(!c)c=t[f].next[x];
                else{queue.push_back(c);fallback[c]=t[f].next[x];}
            }
        }
    }
};
int main(int argc,char** argv){
    if(argc!=4)return 2;
    Trie raw,fold;
    std::ifstream q(argv[1]);
    std::string line;
    while(std::getline(q,line)){
        if(line.size()<16){
            for(char& x:line)x=lower(B(x));
            fold.insert(line,4);
        }else for(size_t j=0;j+16<=line.size();j++){
            std::string s=line.substr(j,16);
            raw.insert(s,1);
            for(char& x:s)x=lower(B(x));
            fold.insert(s,2);
        }
    }
    raw.close();fold.close();
    std::ifstream input(argv[2],std::ios::binary);
    std::ofstream out(argv[3],std::ios::binary);
    U a=0,b=0,flags=0,zero=0,num=0;
    std::vector<B> block(1<<20);
    while(input){
        input.read((char*)block.data(),block.size());
        for(std::streamsize j=0;j<input.gcount();j++){
            U x=block[j];
            if(!x){
                if(++zero==8){out.put(char(flags));flags=0;a=b=0;zero=0;++num;}
            }else if(zero)return 3;
            else if(x>=128)a=b=0;
            else{
                a=raw.t[a].next[x];
                b=fold.t[b].next[lower(x)];
                flags|=raw.t[a].result|fold.t[b].result;
            }
        }
    }
    out.close();
    if(!out || !input.eof() || zero)return 4;
    std::cout<<num<<' '<<raw.t.size()<<' '<<fold.t.size()<<'\n';
}
