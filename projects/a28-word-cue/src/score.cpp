#include "link.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace link28;
using namespace std;
static Pack weights;
static Odds odds;
static Model28 heads[3];
static double loss[scale];
struct Trace {
    array<Q,4> q{};
    Big address[2]{};
    U present[2]{};
    int delta[2]{};
};
struct Output {
    vector<Trace> bits;
    double score[4]{};
    U available=0,hits[2]{},moves[2]{};
};
static void process(const Base& b,MultiMemory& m,Byte c,Output& out,ofstream& log){
    Step s(b,m);
    Features near(m,Cue::read(m,false)),far(m,Cue::read(m,true));
    Cues cue(m);
    for(U k=0;k<8;k++){
        auto& row=out.bits.emplace_back();
        U y=(c>>(7-k))&1;
        int v=(s.skip||m.pos<8)?0:clamp(weights.part(near,s.p,false)+weights.part(far,s.p,true));
        U old=odds.apply(s.prob(),v);
        row.q.fill(Q(old));
        if(cue.active(s.p,k)){
            out.available++;
            for(U j=0;j<3;j++){
                Big key=cue.key(j!=1,s.p,k);
                Big r=heads[j].find(key);
                int d=heads[j].delta(r);
                row.q[1+j]=Q(odds.apply(old,d));
                if(j<2){
                    row.address[j]=key;
                    row.present[j]=!!r;
                    row.delta[j]=d;
                    out.hits[j]+=!!r;
                    out.moves[j]+=old!=row.q[1+j];
                }else if(bool(r)!=bool(row.present[0]))throw runtime_error("permutation");
            }
        }
        log.write((char*)row.q.data(),8);
        for(U j=0;j<4;j++)out.score[j]+=loss[y?row.q[j]:scale-row.q[j]];
        s.accept(y);
    }
    m.push(c);
}
static void pair_score(const Base& b,string* sides,ofstream& log){
    Output r[4];
    for(U i=0;i<4;i++){
        MultiMemory m;
        for(unsigned char x:sides[i/2])m.push(x);
        for(unsigned char x:sides[2+i%2])process(b,m,x,r[i],log);
    }
    U mask=0,early=0;
    for(U i=0;i<2;i++)for(U n=0;n<r[i].bits.size();n++){
        auto& a=r[i].bits[n];auto& c=r[i+2].bits[n];
        U flags=0;
        for(U j=0;j<4;j++)flags|=U(a.q[j]!=c.q[j])<<j;
        for(U j=0;j<2;j++){
            flags|=U(a.address[j]!=c.address[j])<<(4+j);
            flags|=U(a.present[j]||c.present[j])<<(6+j);
            flags|=U(a.delta[j]!=c.delta[j])<<(8+j);
            flags|=U(a.address[j]!=c.address[j] && (a.present[j]||c.present[j]))<<(10+j);
        }
        mask|=flags;if(n<8)early|=flags;
    }
    int split=-1,gap[4]{};
    for(U i=0;i<min(sides[2].size(),sides[3].size());i++){
        U diff=Byte(sides[2][i])^Byte(sides[3][i]);
        if(!diff)continue;
        U k=__builtin_clz(diff)-24;
        split=int(8*i+k);
        U bit=(Byte(sides[2][i])>>(7-k))&1;
        for(U j=0;j<4;j++){
            auto x=r[0].bits[split].q[j],y=r[2].bits[split].q[j];
            if(x!=r[1].bits[split].q[j]||y!=r[3].bits[split].q[j])throw runtime_error("prefix");
            gap[j]=(int(x)-int(y))*(bit?1:-1);
        }
        break;
    }
    cout<<mask<<' '<<early<<' '<<split;
    for(int j:gap)cout<<' '<<j;
    for(U j=0;j<4;j++)for(U i=0;i<4;i++)cout<<' '<<r[i].score[j]/sides[2+i%2].size();
    cout<<'\n';
}
int main(int argc,char** argv){
    if(argc!=11)return 2;
    Base b(argv+1);
    weights.load(argv[4]);
    for(U i=0;i<3;i++)heads[i].load(argv[i+5]);
    for(U i=1;i<scale;i++)loss[i]=16-log2(double(i));
    cout<<setprecision(17);
    ofstream out(argv[10],ios::binary);
    if(string(argv[8])=="pair"){
        ifstream in(argv[9],ios::binary);
        while(in.peek()!=EOF){
            string text[4];
            for(auto& s:text){
                int n=in.get();
                if(n<1)return 3;
                s.resize(n);
                if(!in.read(s.data(),n))return 4;
            }
            pair_score(b,text,out);
        }
    }else{
        docs(bytes(argv[9]),[&](const Byte* p,U n){
            MultiMemory m;
            Output r;
            for(U i=0;i<n;i++){
                process(b,m,p[i],r,out);
                r.bits.clear();
            }
            cout<<n<<' '<<r.available<<' '<<r.hits[0]<<' '<<r.hits[1]<<' '<<r.moves[0]<<' '<<r.moves[1];
            for(double s:r.score)cout<<' '<<s;
            cout<<'\n';
        });
    }
    out.close();
    return !out;
}
