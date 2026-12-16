// Evaluation only. Record case-sensitive and folded raw-substring presence
// independent of title or acronym extraction, including within longer names.
#include <array>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cstring>
using U=uint32_t;
using Big=uint64_t;
constexpr U mask=131071;
static std::array<U,mask+1> heads;
inline U index8(const char* p){
    Big x;
    std::memcpy(&x,p,8);
    return U((x*0x9e3779b97f4a7c15ull)>>47);
}
static std::string lower(std::string s){
    for(char& c:s) if(c>='A' && c<='Z')c+=32;
    return s;
}
struct Name {
    U next;
    std::string text,fold;
    U count=0,exact=0;
};
int main(int argc,char** argv){
    if(argc!=3)return 2;
    std::ifstream source(argv[1],std::ios::binary|std::ios::ate);
    if(!source || source.tellg()<8)return 3;
    std::string raw(source.tellg(),0);
    source.seekg(0);
    if(!source.read(raw.data(),raw.size()))return 4;
    std::string fold=lower(raw);
    std::ifstream f(argv[2]);
    std::string line;
    std::vector<Name> words(1);
    while(std::getline(f,line)){
        if(line.size()<8)return 5;
        auto key=lower(line);
        U j=index8(key.data());
        words.push_back({heads[j],line,key});
        heads[j]=U(words.size()-1);
    }
    for(size_t i=0;i+8<=raw.size();i++){
        for(U j=heads[index8(fold.data()+i)];j;j=words[j].next){
            auto& e=words[j];
            if(!fold.compare(i,e.fold.size(),e.fold)){
                ++e.count;
                if(!raw.compare(i,e.text.size(),e.text))++e.exact;
            }
        }
    }
    for(size_t j=1;j<words.size();j++)std::cout<<words[j].exact<<' '<<words[j].count<<'\n';
}
