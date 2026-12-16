// Independent A10 reference. Usage: codebook PATH/810.all 810
// stdout contains hex(shared) then hex(shuffled), in original byte order.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using U = uint32_t;
using Cost = int64_t;
using Codes = std::array<uint8_t, 256>;

unsigned exponent(U n) {
    return 31u - __builtin_clz(n);  // callers guarantee n != 0
}

Cost nlogn(U n) {
    if (!n) return 0;
    const unsigned e = exponent(n);
    uint64_t x = uint64_t(n) << (31-e);
    Cost log = e;
    for (unsigned i=0; i<18; ++i) {
        x = (x*x) >> 31;
        const bool carry = x >= (uint64_t(1) << 32);
        log = log*2 + carry;
        if (carry) x >>= 1;
    }
    return log*n;
}

// Small neighbour counts recur often; avoid allocating a table per input byte.
Cost lookup(U n) {
    static const auto cache = [] {
        std::vector<Cost> values(16384);
        for (U i=0; i<values.size(); ++i) values[i] = nlogn(i);
        return values;
    }();
    return n < cache.size() ? cache[n] : nlogn(n);
}

struct Group {
    std::array<std::array<U,256>,2> neighbors{};
    U count = 0;
    U parent = 0;
    U decision = 0;
    Cost cost = 0;
};

// Compute the sum of both marginal codelengths, without mixing left and
// right totals. A document's first or last byte has just one neighbour.
Cost combined(const Group& a, const Group& b) {
    Cost cost = 0;
    for (unsigned d=0; d<2; ++d) {
        U total = 0;
        for (unsigned x=0; x<256; ++x) {
            const U n = a.neighbors[d][x] + b.neighbors[d][x];
            total += n;
            cost -= lookup(n);
        }
        cost += lookup(total);
    }
    return cost;
}

void count(const char* name, std::vector<Group>& groups) {
    std::ifstream f(name,std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0 || uint64_t(f.tellg()) > std::numeric_limits<U>::max())
        throw std::runtime_error("invalid input size");
    std::vector<uint8_t> data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(data.data()),data.size()))
        throw std::runtime_error("read failed");
    size_t i=0;
    while (i<data.size()) {
        U prev = 0;
        while (i<data.size() && data[i]) {
            const U x=data[i++];
            ++groups[x].count;
            if (prev) {
                ++groups[x].neighbors[0][prev];
                ++groups[prev].neighbors[1][x];
            }
            prev=x;
        }
        if (!prev) throw std::runtime_error("empty document");
        for (unsigned j=0;j<8;++j)
            if (i==data.size() || data[i++]) throw std::runtime_error("bad separator");
    }
}

Codes cluster(std::vector<Group>& groups) {
    // Each new group gets a larger ID than all surviving groups. Heap order
    // is (signed cost increase, smaller ID, larger ID); skip retired pairs.
    using Pair = std::tuple<Cost,U,U>;
    std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> pairs;
    U active = 0;
    auto insert = [&](U b) {
        for (U a=1; a<b; ++a)
            if (groups[a].count && !groups[a].parent)
                pairs.emplace(combined(groups[a],groups[b])-groups[a].cost-groups[b].cost,a,b);
        ++active;
    };
    for (U x=1; x<256; ++x) if (groups[x].count) {
        groups[x].cost = combined(groups[0],groups[x]);
        insert(x);
    }
    U next=256;
    while (active>1) {
        if (pairs.empty()) throw std::logic_error("incomplete merge tree");
        const auto [delta,a,b] = pairs.top();
        pairs.pop();
        Group &l=groups[a], &r=groups[b];
        if (l.parent || r.parent) continue;
        Group& parent=groups[next];
        parent.cost=l.cost+r.cost+delta;
        parent.count=l.count+r.count;
        for (U d=0;d<2;++d)
            for (U x=0;x<256;++x)
                parent.neighbors[d][x]=l.neighbors[d][x]+r.neighbors[d][x];
        l.parent=r.parent=next;
        l.decision=l.count<r.count;
        r.decision=1-l.decision;
        active-=2;
        insert(next++);
    }
    Codes codes{};
    for (U x=1;x<256;++x) {
        // Walking leaf to root shifts old decisions out past the eighth bit.
        for (U id=x;groups[id].parent;id=groups[id].parent)
            codes[x]=uint8_t((codes[x]<<1) | groups[id].decision);
    }
    return codes;
}

Codes shuffle(Codes codes, const std::vector<Group>& groups, U seed) {
    std::array<std::vector<U>,32> bins;
    for (U x=1;x<256;++x)
        if (groups[x].count) bins[exponent(groups[x].count)].push_back(x);
    U s = seed ^ 0xB139C57Du;
    for (const auto& bin : bins) {
        for (size_t n=bin.size();n>1;--n) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            std::swap(codes[bin[n-1]], codes[bin[s%n]]);
        }
    }
    return codes;
}

void print(const Codes& codes) {
    constexpr char hex[]="0123456789abcdef";
    for (auto code:codes) std::cout << hex[code>>4] << hex[code&15];
    std::cout << '\n';
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("expected stream path and integer seed");
    const std::string seed=argv[2];
    size_t used = 0;
    const auto value=std::stoull(seed,&used);
    if (used!=seed.size() || value>std::numeric_limits<U>::max())
        throw std::runtime_error("invalid seed");
    std::vector<Group> groups(511);
    count(argv[1],groups);
    const auto shared=cluster(groups);
    print(shared);
    print(shuffle(shared, groups, U(value)));
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
