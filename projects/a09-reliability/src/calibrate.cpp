#include "gate.hpp"
#include "tree.hpp"
#include <iostream>
#include <sys/resource.h>
using namespace a09;
using a06::tree_detail::unit;

struct Costs {
    Big bits[actions]{};
    void add(const Costs& b) {
        for(U j=0;j<actions;j++) bits[j]+=b.bits[j];
    }
    U select(U fallback=actions) const {
        U a=std::min_element(bits,bits+actions)-bits;
        return fallback<actions && bits[a]+8*unit>=bits[fallback]?fallback:a;
    }
};

template<typename F>
void replay(const std::string& path,U targets,F fn) {
    U count=0;
    docs(bytes(path),[&](const Byte* p,U n){
        count+=n;
        Big h=0;
        for(U i=0;i<n;i++){
            U r=1;
            Signal signal;
            for(U j=8;j;j--){
                U y=(p[i]>>(j-1))&1;
                fn(h,r,y,signal);
                r=(r<<1)|y;
            }
            h=(h<<8)|p[i];
        }
    });
    if(count!=targets) throw std::runtime_error("training size");
}

int main(int argc,char** argv){
    if(argc!=6) return 2;
    Big start=ns();
    auto near=Model::load(argv[1]),wide=Model::load(argv[2]);
    std::string dst=argv[5];
    if(near.window!=3 || wide.window!=7) return 3;
    std::vector<U> seen(wide.tree.size());
    replay(argv[3],8*M,[&](Big h,U r,U,Signal&){++seen[leaf(wide,h,r)];});
    for(U i=1;i<seen.size();i++) if(!(wide.tree[i]>>31)) {
        U n=seen[i];
        wide.tree[i]|=U((n>=32)+(n>=128)+(n>=512))<<16;
    }
    wide.save(dst+".supported");
    Big marked=ns();
    std::vector<Costs> grid(cells);
    std::vector<U> loss(scale);
    for(U i=1;i<scale;i++) loss[i]=a06::tree_detail::log_cost(i);
    replay(argv[4],M,[&](Big h,U p,U y,Signal& state){
        U n=near.prob(h,p),word=wide.prob(h,p),w=Q(word);
        Costs& cell=grid[state.address(w,n,word>>16)];
        for(U a=0;a<actions;a++){
            U q=mix(w,n,a);
            cell.bits[a]+=loss[y?q:scale-q];
        }
        state.accept(w,n,y);
    });
    Costs global;
    std::array<Costs,128> coarse{};
    std::array<Costs,1024> partial{};
    for(U j=0;j<cells;j++){
        global.add(grid[j]);coarse[j>>5].add(grid[j]);partial[j>>2].add(grid[j]);
    }
    U fixed=global.select();
    Table gate{};
    std::array<Byte,128> first{};
    std::array<Byte,1024> second{};
    for(U j=0;j<cells;j++){
        U a=first[j>>5]=coarse[j>>5].select(fixed);
        U b=second[j>>2]=partial[j>>2].select(a);
        gate[j]=grid[j].select(b);
    }
    auto write=[&](auto& a,std::string name){
        std::ofstream f(dst+name,std::ios::binary);
        f.write((char*)a.data(),a.size());
        f.close();
        if(!f) throw std::runtime_error("gate write");
    };
    write(gate,".gate");
    auto done=ns();
    write(first,".first");write(second,".second");
    rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)) return 4;
    std::cout<<marked-start<<' '<<done-marked<<' '<<fixed<<' '<<usage.ru_maxrss;
    for(auto x:global.bits) std::cout<<' '<<x;
    std::cout<<'\n';
}
