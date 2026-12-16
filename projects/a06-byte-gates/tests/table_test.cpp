// Synthetic oracle for A06, independent of any training or validation corpus.
// c++ -std=c++17 -O2 tests/table_test.cpp -o /tmp/a06-table-test && /tmp/a06-table-test
#include "../src/table.hpp"
#include <cassert>
#include <iostream>
#include <map>
#include <random>
#include <tuple>

using a06::U;
using a06::Row;
using Count = std::pair<U,U>; // positives, total
using Address = std::tuple<U,U,U>; // order, prefix, suffix
constexpr U mods[] = {1, 256, 65536, 16777216};

static uint16_t rounded(uint64_t a, uint64_t b) {
    return uint16_t(std::clamp<uint64_t>((65536 * a + b / 2) / b, 1, 65535));
}

static U key_of(Address a) {
    return (std::get<1>(a) << 24) + std::get<2>(a);
}

static void check(const std::vector<Row>& rows, U budget) {
    auto table = a06::fit_table(rows, budget);
    std::map<Address,Count> counts;
    for (U p = 1; p < 256; ++p) counts[{0,p,0}] = {};
    for (auto r : rows) {
        for (U step = 0; step < 8; ++step) {
            U p = (1u << step) | (r.byte >> (8 - step));
            for (U d = 0; d <= 3; ++d) {
                auto& c = counts[{d,p,r.hist % mods[d]}];
                c.first += (r.byte >> (7 - step)) & 1;
                c.second++;
            }
        }
    }
    std::vector<Address> ranked;
    for (auto& c : counts) if (std::get<0>(c.first)) ranked.push_back(c.first);
    std::sort(ranked.begin(), ranked.end(), [&](Address x, Address y) {
        auto nx = counts.at(x).second, ny = counts.at(y).second;
        return nx != ny ? nx > ny : x < y;
    });
    for (size_t j = (budget-16)/6-255; j < ranked.size(); ++j) counts.erase(ranked[j]);
    std::map<U,uint16_t> oracle;
    for (auto& entry : counts) {
        auto [d,p,h] = entry.first;
        auto [s,n] = entry.second;
        if (d == 0) {
            oracle[key_of(entry.first)] = rounded(2*s+1, 2*n+2);
        } else {
            auto parent = oracle.at(key_of({d-1,p,h % mods[d-1]}));
            uint64_t value = (uint64_t(s)*65536 + uint64_t(parent)*8 + (n+8)/2) / (n+8);
            oracle[key_of(entry.first)] = uint16_t(std::clamp<uint64_t>(value,1,65535));
        }
    }
    assert(table.keys.size() == oracle.size() && table.probs.size() == oracle.size());
    assert(16 + 6*table.keys.size() <= budget);
    size_t i = 0;
    for (auto [key, value] : oracle) {
        assert(table.keys[i] == key && table.probs[i] == value);
        assert(table.predict(key & 0xffffffu, key >> 24) == value);
        ++i;
    }
    std::vector<U> hist = {0, 1, 255, 0x0201, 0xff01, 0x010203, 0xff0203, 0xffffff,
                           0x10001, 0x123400, 0xff010203, 0xffffffff};
    for (size_t j = 0; j < rows.size() && j < 20; ++j) hist.push_back(rows[j].hist);
    for (U p = 1; p < 256; ++p) for (U h : hist) {
        U d = 3;
        while (d && !oracle.count(key_of({d,p,h % mods[d]}))) --d;
        assert(table.predict(h,p) == oracle.at(key_of({d,p,h % mods[d]})));
    }
}

int main() {
    constexpr U minimal = 16+255*6;
    bool rejected = false;
    try { (void)a06::fit_table({},minimal-1); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { (void)a06::fit_table({{0x10001,255}},minimal); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    check({},minimal);
    std::vector<Row> ties = {{0x010203,0},{0x040203,255},{0xff0203,0},{0xffffff,255}};
    for (U i = 0; i < 80; ++i) check(ties, minimal + 6*i + (i%6));
    std::mt19937 rng(322);
    std::vector<Row> mixed;
    for (U i = 0; i < 600; ++i) {
        U hist = 0;
        for (int d = 0; d < 3; ++d) hist = 256*hist + 1 + rng()%9;
        mixed.push_back({hist,U(rng()%256)});
    }
    for (U bytes : {minimal, 1600u, 4096u, 8192u, 15413u, 32000u, 262144u})
        check(mixed,bytes);
    auto one = a06::fit_table({{0x010203,255}},262144);
    // All four orders for p=1 have distinct probabilities.
    assert(one.predict(0,1) != one.predict(3,1));
    assert(one.predict(3,1) != one.predict(0x0203,1));
    assert(one.predict(0x0203,1) != one.predict(0x010203,1));
    assert(one.predict(0xff0203,1) == one.predict(0x0203,1));
    assert(one.predict(0xff0003,1) == one.predict(3,1));
    assert(one.predict(0xff0000,1) == one.predict(0,1));
    std::cout << "PASS 88 scalar map comparisons, ranks, budget, root coverage and backoff\n";
}
