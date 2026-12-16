// This header contains just the independent forward pass and UTF-8 checks.
#include "independent29.hpp"
using Path=tuple<Cost,Cost,Word>;
array<Cost,Q> logs{};

// Compute the two edge costs for each position once. Prefix order is
// unsigned big-endian, equivalent to lexicographic byte order at equal depths.
array<Path,2> branch(const string& prompt,const Path& node,int depth) {
    const auto [score,prior,path]=node;
    auto [b,n]=predict(prompt,path,depth,0);
    array<Path,2> children;
    for (int y=0;y<2;++y) {
        Cost old=logs[y?b:Q-b], updated=logs[y?n:Q-n];
        children[y]={score+8*updated-7*old,prior+old,2*path+y};
    }
    return children;
}

struct Beam {
    int visits=0,edges=0;
    Path first(const string& prompt) {
        vector<Path> beam(1);
        for (int depth=0;depth<32;++depth) {
            vector<Path> fresh;
            for (const auto& p:beam) {
                ++visits;
                for (auto c:branch(prompt,p,depth)) {
                    if (!possible(get<2>(c),depth+1)) continue;
                    ++edges;
                    fresh.insert(lower_bound(fresh.begin(),fresh.end(),c),c);
                    if (fresh.size()>8) fresh.pop_back();
                }
            }
            check(!fresh.empty(),"empty layer");
            beam.swap(fresh);
        }
        return beam[0];
    }
};

struct Bound {
    const string& prompt;
    Word folded;
    Path best{};
    int count=0;
    void explore(const Path& node,int depth) {
        if (depth==32) {
            if (!count || node<best) best=node;
            ++count;
            return;
        }
        auto children=branch(prompt,node,depth);
        if (depth<24) {
            // Each letter has exactly two case variants differing at bit 5.
            if (depth%8==2) {
                for (const auto& c:children) explore(c,depth+1);
            } else explore(children[(folded>>(23-depth))&1],depth+1);
        } else {
            // The final byte must be ASCII to end a legal four-byte string.
            explore(children[0],depth+1);
            if (depth>24) explore(children[1],depth+1);
        }
    }
};

Word read_big(int length) {
    Word x=0;
    for (int i=0;i<length;++i) {
        int v=cin.get();
        check(v>=0,"missing bytes");
        x=256*x+v;
    }
    return x;
}

int main() try {
    for (int i=1;i<Q;++i) logs[i]=fixed_log(i);
    for (int n=cin.get();n!=EOF;n=cin.get()) {
        string prompt(n,'\0');
        check(n>0 && cin.read(prompt.data(),n),"prompt");
        Beam beam;
        auto open=beam.first(prompt);
        Word path=read_big(4);
        Cost stats[4];
        check(bool(cin.read(reinterpret_cast<char*>(stats),sizeof stats)),"frozen record");
        check(open==Path(stats[0],stats[1],path),"beam winner or tie differs");
        check(beam.visits==stats[2] && beam.edges==stats[3],"expansion count");
        // Only now use the observed prefix in an exhaustive counterfactual.
        Word folded=read_big(3)|0x202020u;
        Bound bound{prompt,folded};
        bound.explore(Path{},0);
        check(bound.count==1024,"incomplete enumeration");
        auto [score,cost,best]=bound.best;
        bool hit=((path>>8)|0x202020u)==folded;
        check(!hit || bound.best<=open,"impossible winner");
        check(hit || bound.best!=open,"invalid equality");
        cout<<(hit?'H':open<bound.best?'E':'R')<<' '<<score<<' '<<cost<<' '
            <<hex<<setfill('0')<<setw(8)<<best<<dec<<' '<<int(stats[0]==score)<<' '
            <<int(stats[0]==score && stats[1]==cost)<<'\n';
    }
    check(cin.eof(),"input error");
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
