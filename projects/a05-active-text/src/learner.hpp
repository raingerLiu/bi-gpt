#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace a05 {
using U = uint32_t;
using Wide = unsigned __int128;
constexpr U lanes = 8, members = 3, roots = members*lanes;
constexpr U prefix = 32, suffix = 64, warm = 512, fan = 4, updates = 4096;
using Prefix = std::array<uint8_t, prefix>;
struct Sample {
    Prefix visible;
    std::array<uint8_t, suffix> hidden;
};
static_assert(sizeof(Sample)==96);

struct Node {
    U zero{}, one{}, child{}, bit{};
};
static_assert(sizeof(Node)==16);
struct Counts {
    U used{}, depth{}, seen[2]{};
    U cells[2][32]{};
};

inline U leaf(const std::vector<Node>& nodes, U at, U state) {
    while (nodes[at].child)
        at=nodes[at].child+((state >> nodes[at].bit) & 1u);
    return at;
}

struct Odds {
    U one{}, total{};
};

inline Odds predict(const std::vector<Node>& nodes, U lane, U state) {
    U one=0,total=0;
    for (U j=0; j<members; ++j) {
        auto& node=nodes[leaf(nodes, members*lane+j,state)];
        one+=node.one;
        total+=node.one+node.zero;
    }
    return {(one<<1)+members, (total<<1)+(members<<1)};
}

class Learner {
    std::vector<Counts> stats;
    void split(U idx, U lane, U member) {
        const Counts& c=stats[idx];
        U n=c.seen[0]+c.seen[1], best=32;
        Wide num=0,den=1;
        for (U b=0; b<32; ++b) {
            if ((c.used>>b)&1u) continue;
            if (b>=lane && (b-lane)%3==member) continue;
            U right=c.cells[0][b]+c.cells[1][b], left=n-right;
            if (right<16 || left<16) continue;
            __int128 delta=__int128(n)*c.cells[1][b]-__int128(right)*c.seen[1];
            Wide a=Wide(delta*delta), d=Wide(left)*right;
            if (a>=n*d && a*den>num*d) {
                num=a; den=d; best=b;
            }
        }
        if (best==32) return;
        U z=c.cells[0][best],o=c.cells[1][best];
        Counts next{};
        next.depth=c.depth+1;
        next.used=c.used | (1u<<best);
        nodes[idx]={0,0,U(nodes.size()),best};
        nodes.push_back({c.seen[0]-z,c.seen[1]-o,0,0});
        nodes.push_back({z,o,0,0});
        stats.push_back(next);
        stats.push_back(next);
    }

    void learn_bit(U lane,U state,U y) {
        for (U m=0; m<members; ++m) {
            U j=leaf(nodes,members*lane+m,state);
            if (y) ++nodes[j].one; else ++nodes[j].zero;
            auto& c=stats[j];
            if (c.depth>=16) continue;
            ++c.seen[y];
            for (U k=0;k<32;++k) c.cells[y][k]+=(state>>k)&1u;
            U n=c.seen[0]+c.seen[1];
            if (n>=128 && !(n&(n-1))) split(j,lane,m);
        }
    }

public:
    std::vector<Node> nodes;
    Learner(): stats(roots),nodes(roots) {}
    U disagreement(const Prefix& visible) const {
        U state=0, votes=0;
        for (U i=prefix-12; i<prefix-8; ++i) state=(state<<8)|visible[i];
        for (U i=prefix-8; i<prefix; ++i) {
            for (U b=0;b<lanes;++b) {
                U yes=0;
                for (U m=0;m<members;++m) {
                    auto& node=nodes[leaf(nodes,members*b+m,state)];
                    yes+=(node.one>node.zero);
                }
                votes+=yes!=0 && yes!=members;
                state=(state<<1) | ((visible[i]>>(7-b))&1u);
            }
        }
        return votes;
    }

    void update(const Sample& s) {
        U state=0;
        for (U i=prefix-4;i<prefix;++i) state=(state<<8)|s.visible[i];
        for (auto x:s.hidden) {
            for (U b=0;b<8;++b) {
                U y=(x>>(7-b))&1u;
                learn_bit(b,state,y);
                state=(state<<1)|y;
            }
        }
    }
};
} // namespace a05
