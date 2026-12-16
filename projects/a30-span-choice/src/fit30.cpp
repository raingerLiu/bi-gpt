#include "choice.hpp"
#include <sys/resource.h>
using namespace a30;
struct Vote {
    U wins=0,losses=0,n=0;
    void add(bool yes,bool orig){
        ++n;
        wins+=yes&&!orig;
        losses+=!yes&&orig;
    }
};
int main(int argc,char** argv){
    if(argc!=9)return 2;
    auto t=ns();
    a29::Model model(argv+1,PLAIN);
    Table30 tab;
    tab.load(argv[6]);
    auto stream=bytes(argv[7]);
    std::array<Vote,dims> leaves{};
    U eligible=0;
    docs(stream,[&](const Byte* p,U n){
        MultiMemory m;
        for(U i=0;i+3<=n;i++){
            if(i && p[i-1]==32){
                ++eligible;
                Key key(m);
                auto e=tab.find(key);
                if(e){
                    MultiMemory ctx;
                    for(U j=i>128?i-128:0;j<i;j++)ctx.push(p[j]);
                    auto r=model.search(ctx,false);
                    Byte out[4];
                    unpack(r.best.bits,out);
                    leaves[e->cell(key.dist,r.best.score)].add(hit(p+i,e->text),hit(p+i,out));
                }
            }
            m.push(p[i]);
        }
    });
    U count=0,plus=0,minus=0;
    for(auto x:leaves){count+=x.n;plus+=x.wins;minus+=x.losses;}
    std::cout<<eligible<<' '<<count<<' '<<plus<<' '<<minus;
    for(U size:{1u,4u,16u,64u,192u,dims}){
        U width=dims/size,active=0;
        for(U j=0;j<dims;j+=width){
            int net=0;
            for(U k=j;k<j+width;k++)net+=int(leaves[k].wins)-int(leaves[k].losses);
            bool use=net>=3 || (net>-3 && tab.gate[j]);
            if(use)++active;
            std::fill_n(tab.gate.begin()+j,width,Byte(use));
        }
        std::cout<<' '<<active;
    }
    U taken=0,good=0,bad=0;
    for(U j=0;j<dims;j++)if(tab.gate[j]){
        taken+=leaves[j].n;good+=leaves[j].wins;bad+=leaves[j].losses;
    }
    std::ofstream out(argv[8],std::ios::binary);
    out.write((char*)tab.gate.data(),dims);
    out.close();if(!out)return 3;
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r))return 4;
    std::cout<<' '<<taken<<' '<<good<<' '<<bad<<' '<<ns()-t<<' '<<r.ru_maxrss<<'\n';
    for(auto x:leaves)std::cout<<x.n<<' '<<x.wins<<' '<<x.losses<<'\n';
}
