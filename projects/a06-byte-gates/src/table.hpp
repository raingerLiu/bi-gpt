#pragma once
#include "common.hpp"
#include <array>
#include <limits>
#include <stdexcept>

namespace a06 {

struct Table {
    std::vector<U> keys;
    std::vector<uint16_t> probs;

    // A missing suffix shortens the next search interval. Earlier prefixes
    // cannot match, and all subsequent query keys are <= the current one.
    uint16_t predict(U hist, U prefix) const {
        const U root = prefix << 24;
        U lo = 0, hi = U(keys.size());
        for (U mask = history; ; mask >>= 8) {
            const U key = root | (hist & mask);
            U begin = lo;
            while (begin < hi) {
                const U mid = begin + ((hi - begin) >> 1);
                const U value = keys[mid];
                if (value == key) return probs[mid];
                if (value < key) {
                    begin = mid + 1;
                    if (value < root) lo = begin;
                } else {
                    hi = mid;
                }
            }
            if (key == root) throw std::logic_error("missing table root");
            // Keys with unavailable leading bytes can repeat after shortening.
            while ((mask >> 8) && (hist & mask) == (hist & (mask >> 8))) mask >>= 8;
        }
    }
};

namespace table_detail {
struct Entry { U key, ones, n; };

constexpr U order(U key) {
    return (key & 0xff0000u) ? 3 : (key & 0xff00u) ? 2 : (key & 255u) ? 1 : 0;
}

inline bool better(const Entry& a, const Entry& b) {
    if (a.n != b.n) return a.n > b.n;
    if (order(a.key) != order(b.key)) return order(a.key) < order(b.key);
    return a.key < b.key;
}

inline void observe(Entry* counts, U byte) {
    U prefix = 1;
    for (U step = 8; step; --step) {
        const U bit = (byte >> (step - 1)) & 1u;
        counts[prefix].ones += bit;
        ++counts[prefix].n;
        prefix = (prefix << 1) | bit;
    }
}
}  // namespace table_detail

inline Table fit_table(const std::vector<Row>& rows, U budget) {
    using namespace table_detail;
    constexpr U roots = 255, unit = sizeof(U) + sizeof(uint16_t);
    if (budget < header_bytes + roots * unit) throw std::invalid_argument("table budget too small");
    if (rows.size() > std::numeric_limits<U>::max()) throw std::length_error("table row count");
    const U cap = (budget - header_bytes) / unit - roots;
    std::vector<Entry> retained;
    retained.reserve(roots + std::min<uint64_t>(cap, uint64_t(rows.size()) * 24));
    std::array<Entry,256> base{};
    for (auto r : rows) {
        if (!(r.hist & 255u) || !(r.hist & 0xff00u) || !(r.hist & 0xff0000u) ||
            r.byte > 255) throw std::invalid_argument("expected three nonzero history bytes");
        observe(base.data(), r.byte);
    }

    // Sort one packed word per training row at a time. Only the current
    // suffix counts and top cap keys are needed, even if every suffix differs.
    if (cap) {
        std::vector<U> packed(rows.size());
        for (U mask : {255u, 65535u, history}) {
            for (U i = 0; i < rows.size(); ++i)
                packed[i] = ((rows[i].hist & mask) << 8) | rows[i].byte;
            std::sort(packed.begin(), packed.end());
            for (U start = 0; start < packed.size();) {
                const U suffix = packed[start] >> 8;
                U end = start + 1;
                while (end < packed.size() && (packed[end] >> 8) == suffix) ++end;
                if (retained.size() < cap || end - start >= retained.front().n) {
                    std::array<Entry,256> counts{};
                    for (U i = start; i < end; ++i) observe(counts.data(), packed[i] & 255u);
                    for (U p = 1; p <= roots; ++p) {
                        if (!counts[p].n) continue;
                        Entry item = counts[p];
                        item.key = (p << 24) | suffix;
                        if (retained.size() < cap) {
                            retained.push_back(item);
                            if (retained.size() == cap)
                                std::make_heap(retained.begin(), retained.end(), better);
                        } else if (better(item, retained.front())) {
                            std::pop_heap(retained.begin(), retained.end(), better);
                            retained.back() = item;
                            std::push_heap(retained.begin(), retained.end(), better);
                        }
                    }
                }
                start = end;
            }
        }
    }
    for (U p = 1; p <= roots; ++p)
        retained.push_back({p << 24, base[p].ones, base[p].n});
    std::sort(retained.begin(), retained.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });

    // Parent frequency is at least the child's; shorter order wins ties.
    // A nonzero leading byte also makes every child key strictly larger.
    Table t;
    t.keys.reserve(retained.size());
    t.probs.reserve(retained.size());
    for (auto e : retained) {
        uint16_t probability;
        if (U depth = order(e.key)) {
            U parent = e.key & (0xff000000u | (history >> ((4 - depth) << 3)));
            auto it = std::lower_bound(t.keys.begin(), t.keys.end(), parent);
            if (it == t.keys.end() || *it != parent) throw std::logic_error("missing parent");
            probability = posterior(e.ones, e.n, t.probs[it - t.keys.begin()]);
        } else {
            probability = prior(e.ones, e.n);
        }
        t.keys.push_back(e.key);
        t.probs.push_back(probability);
    }
    return t;
}

} // namespace a06
