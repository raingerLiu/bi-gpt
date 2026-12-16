// Independent bit-beam audit. Uses our previous reference functions for
// recognized words, memory votes, local tree and decoded residual tables.
#include "independent28.hpp"
#include <tuple>
using Cost=int64_t;
const array<string,7> modes={"mix","plain","gain","base","recent","wrong","boost"};

// The path is the only model input in addition to the given prompt. Rebuild
// the whole context from the available bytes and replay the known high bits.
pair<int,int> predict(const string& prompt,Word path,int bits,int mode) {
    int k=bits%8;
    string text=prompt;
    for (int d=bits-8;d>=0;d-=8) text.push_back(char((path>>d)&255));
    int n=text.size();
    Word prefix=path%Word(1<<k),p=prefix+(1<<k);
    Sum history=0;
    for (int j=max(0,n-7);j<n;++j) history=256*history+uint8_t(text[j]);
    int raw=tree(history,p), q=raw, surprise=0;
    for (int t=0;t<k;++t) {
        int v=tree(history,p>>(k-t));
        if (!(prefix>>(k-1-t)&1)) v=Q-v;
        surprise+=(v<4096)+(v<8192)+(v<16384)+(v<32768);
    }
    if (n<11 || count(text.end()-11,text.end(),text.back())!=11) {
        Match primary{};
        vector<Match> hits;
        int tries=0;
        for (int j=n-1;j>=3 && n-j<=8189 && tries<8;--j) {
            if (slot(text,j)!=slot(text,n)) continue;
            ++tries;
            int length=0;
            while (length<min({j,32,8192-n+j}) && text[j-length-1]==text[n-length-1]) ++length;
            if (length>=3) {
                hits.push_back({length,n-j,uint8_t(text[j])});
                if (length>primary.length) primary=hits.back();
            }
        }
        Vote vote=pick(hits,prefix,7-k,false);
        if (vote.bit>=0) {
            bool different=false;
            for (Match h:hits) different|=primary.byte!=h.byte;
            int group=different ? 1+((primary.byte>>(8-k))!=int(prefix)) : 0;
            int action=baseline.policy[group*cells+address(vote,k,surprise,q)];
            q=actual_mass(q,vote.bit,action);
        }
        if (n>=11) {
            auto offer=baseline.lookup(hash11(history,text,n),primary);
            q=baseline.long_step(offer,q,k,prefix,surprise);
        }
        if (n>=8) q=odds(q,baseline.delta(Cues(text,n,Word(history)).indices(p)));
    }
    Context ctx(text,n);
    int delta=0;
    if (ctx.enabled && k>=3 && (prefix>>(k-2))==1) {
        Word sentinel=1u<<(k-3);
        Sum id=perm64((mode==4?ctx.latest:ctx.capital)^(sentinel+prefix%sentinel));
        delta=(mode==4?closest:mode==5?reconnected:specific).get(id);
    }
    return {q,odds(q, mode==6 ? 8*delta : delta)};
}

// Decide feasibility directly from UTF-8 ranges. Test candidate completions
// only within this byte, requiring room to complete any newly opened scalar.
bool valid(Word bytes, int len) {
    int need=0, low=0, high=0;
    for (int i=0;i<len;++i) {
        int c=(bytes>>(8*(len-i-1)))&255;
        if (need) {
            if (c<low || c>high) return false;
            --need;
            low=128; high=191;
        } else if (c>=128) {
            if (c<194 || c>244) return false;
            need=c<224?1:c<240?2:3;
            low=c==224?160:c==240?144:128;
            high=c==237?159:c==244?143:191;
        }
    }
    return need<=4-len;
}

bool possible(Word path, int bits) {
    int len=(bits+7)/8;
    int missing=8*len-bits;
    for (Word suffix=0;suffix<(1u<<missing);++suffix)
        if (valid((path<<missing)+suffix,len)) return true;
    return false;
}

void search(const string& prompt,int mode) {
    using Node=tuple<Cost,Cost,Word>;
    vector<Node> beam(1);
    int nodes=0,edges=0;
    for (int b=0;b<32;++b) {
        vector<Node> choices;
        for (auto [score,cost,path]:beam) {
            ++nodes;
            auto [base,novel]=predict(prompt,path,b,mode);
            for (Word y=0;y<2;++y) {
                Word expanded=2*path+y;
                if (!possible(expanded,b+1)) continue;
                ++edges;
                Cost original=fixed_log(y?base:Q-base);
                Cost learned=fixed_log(y?novel:Q-novel);
                Cost diff=learned-original;
                Cost increment=mode==3 ? original : mode==2 ? diff :
                               (mode==1 || mode==6) ? learned : original+8*diff;
                choices.emplace_back(score+increment,cost+original,expanded);
            }
        }
        sort(choices.begin(),choices.end());
        check(!choices.empty(),"empty beam");
        if (choices.size()>8) choices.resize(8);
        beam.swap(choices);
    }
    auto [score,base,path]=beam.front();
    check(valid(path,4) && nodes<=256,"invalid result");
    cout<<modes[mode]<<' '<<hex<<setw(8)<<setfill('0')<<path<<dec<<' '
        <<score<<' '<<base<<' '<<nodes<<' '<<edges<<'\n';
}

int main() try {
    // No source id, target, target length or corpus type accompanies a prompt.
    for (int n=cin.get();n!=EOF;n=cin.get()) {
        string prompt(n,'\0');
        check(n>0 && cin.read(prompt.data(),n),"prompt length");
        for (int m=0;m<7;++m) search(prompt,m);
    }
    check(cin.eof(),"input stream");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
