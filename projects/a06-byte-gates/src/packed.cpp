#include "model.hpp"
#include "utf8.hpp"
#include <ctime>
#include <iostream>
using namespace a06;

static Big ns() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC,&t)) throw std::runtime_error("timer");
    return Big(t.tv_sec)*1000000000+t.tv_nsec;
}

// The compact model has no dependency on the unpacked tree during generation.
struct Compact {
    std::vector<U> words;
    explicit Compact(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        Header h{};
        if (!f.read((char*)&h,sizeof(h)) || h.magic!=magic || h.kind!=3 ||
            h.length<256 || h.length>65536 || h.sets) throw std::runtime_error("header");
        words.resize(h.length);
        if (!f.read((char*)words.data(),words.size()*4) || f.peek()!=EOF)
            throw std::runtime_error("bad packed size");
        for (U i=1;i<h.length;i++) {
            U node=words[i];
            if (node>>31) {
                U left=node&history;
                if (left<=i || left>=h.length-1 || ((node>>24)&127)>23)
                    throw std::runtime_error("internal node");
            } else if (!node || node>=scale) throw std::runtime_error("leaf");
        }
    }
    Q predict(U hist,U r) const {
        U w=words[r];
        while (w>>31) w=words[(w&history)+((hist>>((w>>24)&31))&1u)];
        return Q(w);
    }
};

static void pack(const std::string& path,const std::string& dst) {
    auto model=Model::load(path);
    if (model.head.kind!=0) throw std::runtime_error("bit only");
    std::ofstream f(dst,std::ios::binary);
    model.head.kind=3;
    f.write((char*)&model.head,header_bytes);
    for(const auto& node:model.tree.nodes) {
        U w=node.child? (1u<<31)|(U(node.op)<<24)|node.child:node.payload;
        f.write((char*)&w,sizeof(w));
    }
    f.close();
    if(!f) throw std::runtime_error("write");
}

int main(int argc,char** argv) {
    if(argc==4 && std::string(argv[1])=="pack") {pack(argv[2],argv[3]);return 0;}
    if(argc!=6) return 2;
    const Compact model(argv[1]);
    U hist=U(std::stoul(argv[2])),rng=0xD459A721;
    std::string mode=argv[3];
    bool sample=mode=="sample" || mode=="utf8";
    bool valid=mode=="utf8" || mode=="utf8-greedy";
    Utf8 syntax;
    U n=std::stoul(argv[4]);
    std::vector<uint8_t> output(n);
    auto start=ns();
    U remain=n, redirected=0;
    for(auto &dst:output) {
        U state=syntax.state(remain--);
        U r=1;
        for(int k=0;k<8;k++) {
            U threshold=32767;
            if(sample){
                rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
                threshold=rng>>16;
            }
            U b=model.predict(hist,r)>threshold;
            if(valid && !(syntax.choices[state][r]&(1u<<b))) {
                b^=1; ++redirected;
            }
            r=(r<<1)|b;
        }
        dst=uint8_t(r);
        if(valid) syntax.accept(dst);
        hist=next_hist(hist,dst);
    }
    auto elapsed=ns()-start;
    Big hash=0;
    for (auto c:output) hash=(hash^c)*1099511628211ULL;
    std::ofstream f(argv[5],std::ios::binary);
    f.write((char*)output.data(),n);
    f.close();
    if(!f) return 3;
    if(valid && syntax.pending) return 4;
    std::cout<<elapsed<<' '<<hash;
    if(valid) std::cout<<' '<<redirected;
    std::cout<<'\n';
}
