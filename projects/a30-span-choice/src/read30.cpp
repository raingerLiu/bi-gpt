#include "choice.hpp"
using namespace a30;
using std::string;
struct Input{
    std::vector<string> prompts;
    explicit Input(const string& name){
        std::ifstream f(name,std::ios::binary);
        while(f.peek()!=EOF){
            int n=f.get();
            if(n<1 || n>128)throw std::runtime_error("prompt length");
            string text(n,0);
            if(!f.read(text.data(),n))throw std::runtime_error("prompt");
            prompts.push_back(text);
        }
        if(prompts.empty())throw std::runtime_error("empty");
    }
};
struct Request{
    MultiMemory m;
    Key key;
    Path best;
    static MultiMemory& feed(MultiMemory& m,const string& p){
        for(unsigned char c:p)m.push(c);
        return m;
    }
    Request(const string& prompt,const a29::Model& model):key(feed(m,prompt)),best(model.search(m,false).best){}
};
static void complete(const a29::Model& model,MultiMemory& m,const Path& best,const Entry30* entry,Byte* buf){
    if(!entry){model.finish(m,best.bits,buf,64,0xD459A721u);return;}
    U n=entry->size();
    for(U j=0;j<n;j++)m.push(buf[j]=entry->text[j]);
    U rng=0xD459A721u;
    Utf8 syntax;
    for(U j=n;j<64;j++){
        Step z(model.base,m);
        Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
        Cues cue(m);
        U state=syntax.state(64-j);
        for(U k=0;k<8;k++){
            int d=z.skip||m.pos<8?0:clamp(model.pack.part(near,z.p,false)+model.pack.part(far,z.p,true));
            U v=model.odds.apply(z.prob(),d);
            U q=model.link.correct(model.odds,v,cue,true,z.p,k);
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            U y=q>(rng>>16);
            if(!(syntax.choices[state][z.p]&(1u<<y)))y^=1;
            z.accept(y);
        }
        syntax.accept(buf[j]=Byte(z.p));
        m.push(buf[j]);
    }
    if(syntax.pending)throw std::runtime_error("UTF-8");
}
static void bench(const a29::Model& model,const Table30& table,const Input& input,const string& path){
    for(U r=0;r<4;r++){
        U n=r?U(input.prompts.size()):512;
        std::vector<Byte> out(64*n);
        U used=0;
        auto t=ns(CLOCK_MONOTONIC);
        for(U i=0;i<n;i++){
            Request req(input.prompts.at(i),model);
            auto e=table.find(req.key);
            if(e && !table.gate[e->cell(req.key.dist,req.best.score)])e=nullptr;
            used+=!!e;
            complete(model,req.m,req.best,e,out.data()+i*64);
        }
        Big elapsed=ns(CLOCK_MONOTONIC)-t;
        std::cout<<n<<' '<<used<<' '<<elapsed<<'\n';
        std::ofstream f(path+std::to_string(r),std::ios::binary);
        f.write((char*)out.data(),out.size());
        f.close();if(!f)throw std::runtime_error("write");
    }
}
int main(int argc,char** argv){
    if(argc!=10)return 2;
    a29::Model model(argv+1,PLAIN);
    Input input(argv[6]);
    Table30 tabs[3];
    tabs[0].load("main.bin");tabs[0].policy("main.gate");
    if(string(argv[7])=="bench"){
        bench(model,tabs[0],input,argv[8]);
        return 0;
    }
    tabs[1].load("frequency.bin");tabs[1].policy("frequency.gate");
    tabs[2].load("wrong.bin");tabs[2].gate=tabs[0].gate;
    bool qa=string(argv[7])=="qa";
    std::ofstream output(argv[8],std::ios::binary),answers(argv[9],std::ios::binary);
    for(const auto& text:input.prompts){
        Request q(text,model);
        Byte block[4];
        unpack(q.best.bits,block);
        output.write((char*)block,4);
        const Entry30* proposal[7]{};
        for(U k=0;k<3;k++){
            auto e=tabs[k].find(q.key);
            bool accepted=e && tabs[k].gate[e->cell(q.key.dist,q.best.score)];
            proposal[1+k]=accepted?e:nullptr;
            proposal[4+k]=e;
            Byte marker=!e?0:accepted?2:1;
            output.put(char(marker));
            output.write((char*)(e?e->text:block),4);
        }
        if(qa)for(auto e:proposal){
            MultiMemory m;
            for(unsigned char c:text)m.push(c);
            Byte buf[64];
            complete(model,m,q.best,e,buf);
            answers.write((char*)buf,64);
        }
    }
    output.close();answers.close();
    return (!output||!answers)?3:0;
}
