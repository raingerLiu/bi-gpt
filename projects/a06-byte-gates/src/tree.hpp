#pragma once
#include "common.hpp"
#include <array>
#include <queue>
#include <stdexcept>

namespace a06 {
using Mask = std::array<Big,4>;
struct Node {
    U child = 0;     // child==0 means a leaf
    Q payload = 0;   // leaf probability or index of a set
    uint8_t op = 0;  // 0..23 bit index, 24..26 byte offset plus 24
    uint8_t pad = 0;
};
static_assert(sizeof(Node)==8 && sizeof(Mask)==32);

inline U branch(U hist, U op, const Mask& mask) {
    if (op<24) return (hist>>op)&1;
    U x=(hist>>((op-24)<<3))&255;
    return (mask[x>>6]>>(x&63))&1;
}

struct Tree {
    std::vector<Node> nodes;
    std::vector<Mask> sets;

    Q predict(U hist,U prefix) const {
        U j=prefix;
        while (nodes[j].child) {
            const auto& node=nodes[j];
            U d=node.op<24? ((hist>>node.op)&1) : branch(hist,node.op,sets[node.payload]);
            j=node.child+d;
        }
        return nodes[j].payload;
    }

    U bytes() const {return header_bytes+U(nodes.size())*8+U(sets.size())*32;}
};

namespace tree_detail {
constexpr U unit=1<<18;

// -log2(q/65536) in Q18, using normalized binary squaring during training.
inline U log_cost(U q) {
    U b=31-__builtin_clz(q);
    Big x=Big(q)<<(31-b);
    U v=(16-b)*unit;
    for (U step=unit>>1;step;step>>=1) {
        x=(x*x)>>31;
        if (x>=(Big(1)<<32)) {x>>=1; v-=step;}
    }
    return v;
}

struct Counts {
    U y=0,n=0;
    void add(Counts a) {y+=a.y;n+=a.n;}
    Counts minus(Counts b) const {return {y-b.y,n-b.n};}
};

struct Candidate {
    U idx, depth, lo, hi;
    Big gain=0;
    U op=0;
    Mask mask{};
    U cost() const {return op<24?16:48;}
    bool operator<(const Candidate& rhs) const {
        Big a=gain*rhs.cost(),b=rhs.gain*cost();
        return a==b?idx>rhs.idx:a<b;
    }
};

struct Trainer {
    Tree tree;
    std::vector<U> data;
    std::vector<U> log;
    std::priority_queue<Candidate> queue;
    bool allow_sets;
    explicit Trainer(bool use_sets):log(scale),allow_sets(use_sets) {
        for (U i=1;i<scale;i++) log[i]=log_cost(i);
    }

    Big cost(Counts c, Q q) const {
        return Big(log[q])*c.y+Big(log[scale-q])*(c.n-c.y);
    }

    void offer(U idx,U lo,U hi,U depth,U parent=0) {
        Counts all{0,hi-lo};
        for (U j=lo;j<hi;++j) all.y+=data[j]&1;
        Q q=parent?posterior(all.y,all.n,parent):prior(all.y,all.n);
        tree.nodes[idx].payload=q;
        if (depth>=16 || all.n<24 || !all.y || all.y==all.n) return;
        Candidate best{idx,depth,lo,hi};
        const auto base=cost(all,q);
        auto consider=[&](Counts r,U op,Big penalty,const Mask& bits) {
            Counts l=all.minus(r);
            if (r.n<12 || l.n<12) return;
            const Big after=cost(r,posterior(r.y,r.n,q))+cost(l,posterior(l.y,l.n,q));
            if (after+penalty+best.gain<base) {
                best.gain=base-after-penalty;
                best.op=op;best.mask=bits;
            }
        };
        Counts by_byte[3][256]{};
        for (U j=lo;j<hi;j++) {
            U x=data[j]>>1;
            for (U col=0;col<3;++col) {
                auto& c=by_byte[col][(x>>(col*8))&255];
                c.y+=data[j]&1; ++c.n;
            }
        }
        for (U col=0;col<3;col++) {
            Counts bits[8]{};
            auto& freq=by_byte[col];
            U rank[256], k=0;
            Mask seen{};
            for (U x=0;x<256;++x) if (freq[x].n) {
                for (U b=0;b<8;b++) if ((x>>b)&1) bits[b].add(freq[x]);
                if (allow_sets) {
                    rank[k++]=(U(posterior(freq[x].y,freq[x].n,q))<<8)|x;
                    seen[x>>6]|=Big(1)<<(x&63);
                }
            }
            for (U b=0;b<8;b++) consider(bits[b],col*8+b,4*unit,{});
            if (!allow_sets || k<2) continue;
            std::sort(rank,rank+k);
            Counts right{};
            Mask mask{};
            for (U i=0;i+1<k;++i) {
                U x=rank[i]&255;
                right.add(freq[x]); mask[x>>6]|=Big(1)<<(x&63);
                if ((rank[i]>>8)==(rank[i+1]>>8)) continue;
                Mask filled=mask;
                if (2*right.n>all.n)
                    for (U z=0;z<4;z++) filled[z]|=~seen[z];
                consider(right,col+24,4*unit+(k*unit)/2,filled);
            }
        }
        if (best.gain) queue.push(best);
    }

    Tree fit(const std::vector<Row>& rows,U budget) {
        if (budget<256*8+header_bytes) throw std::invalid_argument("tree too small");
        tree.nodes.resize(256);
        U counts[256]{},pos[256]{};
        for (const auto& row:rows)
            for (U k=0;k<8;k++) ++counts[(256+row.byte)>>(8-k)];
        data.resize(rows.size()*8);
        for (U i=1;i<256;i++) pos[i]=pos[i-1]+counts[i-1];
        for (const auto& row:rows) {
            U p=1;
            for (U k=0;k<8;k++) {
                U y=(row.byte>>(7-k))&1;
                data[pos[p]++]=(row.hist<<1)|y;
                p=(p<<1)|y;
            }
        }
        for (U i=1;i<256;i++) offer(i,pos[i]-counts[i],pos[i],0);
        while (!queue.empty() && tree.bytes()+16<=budget) {
            Candidate c=queue.top();queue.pop();
            if (tree.bytes()+c.cost()>budget) continue;
            const auto cut=std::partition(data.begin()+c.lo,data.begin()+c.hi,
                [&](U r){return !branch(r>>1,c.op,c.mask);});
            U mid=U(cut-data.begin());
            U left=U(tree.nodes.size());
            Q payload=0;
            if (c.op>=24) {
                payload=Q(tree.sets.size());
                tree.sets.push_back(c.mask);
            }
            U parent=tree.nodes[c.idx].payload;
            tree.nodes[c.idx]={left,payload,uint8_t(c.op),0};
            tree.nodes.resize(left+2);
            offer(left,c.lo,mid,c.depth+1,parent);
            offer(left+1,mid,c.hi,c.depth+1,parent);
        }
        return std::move(tree);
    }
};
} // tree_detail

inline Tree fit_tree(const std::vector<Row>& rows,U budget,bool sets) {
    return tree_detail::Trainer(sets).fit(rows,budget);
}
} // a06
