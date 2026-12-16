// Offline A09 gate reconstruction. Only the calibration data and frozen
// checkpoints are inputs. Compare the gate after all actions have been chosen.
// c++ -O3 -std=c++17 tests/refit.cpp -o /tmp/a09-refit
// /tmp/a09-refit ../../.runtime/a09
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;
using U = uint32_t;
using Wide = uint64_t;
using Costs = std::array<Wide, 10>;
constexpr U unit = 1u << 18;
constexpr U scale = 1u << 16;
constexpr U weights[] = {0, 1, 2, 4, 8, 16, 32, 48, 56, 64};

Bytes read(const std::string& name) {
    std::ifstream in(name, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() <= 0) throw std::runtime_error("missing file " + name);
    Bytes data(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), data.size()))
        throw std::runtime_error("read failed");
    return data;
}

U u32(const uint8_t* p) {
    return U(p[0]) + (U(p[1]) << 8) + (U(p[2]) << 16) + (U(p[3]) << 24);
}

struct Tree {
    std::vector<U> words;
    Tree(const std::string& name, U width) {
        const Bytes raw = read(name);
        if (raw.size() < 16 || u32(raw.data()) != 0x38414742u || u32(&raw[4]) != width ||
            raw.size() != 16 + Wide(4)*u32(&raw[8]) || u32(&raw[12]))
            throw std::runtime_error("invalid tree");
        for (size_t i=16; i<raw.size(); i+=4) words.push_back(u32(&raw[i]));
        if (words.size() < 256) throw std::runtime_error("missing roots");
        for (size_t i=1; i<words.size(); ++i) {
            U w = words[i];
            if (w >> 31) {
                U child = w & 0xffffffu;
                if (child <= i || child+1 >= words.size() || ((w >> 24)&63) >= 8*width)
                    throw std::runtime_error("invalid split");
            } else if (!(w & 65535u) || (w >> 16) >= (width == 7 ? 4u : 1u)) {
                throw std::runtime_error("invalid leaf");
            }
        }
    }

    U lookup(Wide past, U prefix) const {
        U code = words[prefix];
        while (code >> 31) {
            U branch = (past >> ((code >> 24) & 63)) & 1;
            code = words[(code & 0xffffff) + branch];
        }
        return code;
    }
};

// A06 Q18 cost: normalize to [1, 2) in Q31, then obtain 18 binary log digits.
U loss(U numerator) {
    Wide q = numerator;
    U leading = 0;
    while (q < (Wide(1) << 31)) { q <<= 1; ++leading; }
    U fraction = 0;
    for (unsigned i=0; i<18; ++i) {
        q = q*q / (Wide(1) << 31);
        const bool digit = q >= (Wide(1) << 32);
        fraction = 2*fraction + digit;
        if (digit) q /= 2;
    }
    return (leading - 15)*unit - fraction;
}

int bucket(U q, U first) {
    int count = 0;
    for (U threshold=first; threshold>=256; threshold >>= 1)
        count += q < threshold;
    return count;
}

template<size_t N>
std::vector<Costs> collapse(const std::vector<Costs>& children) {
    std::vector<Costs> parents(children.size()/N);
    for (unsigned i=0; i<children.size(); ++i)
        for (unsigned k=0; k<10; ++k)
            parents[i/N][k] += children[i][k];
    return parents;
}

U choose(const Costs& costs, U parent) {
    U best = U(std::min_element(costs.begin(), costs.end()) - costs.begin());
    return parent < 10 && costs[parent] - costs[best] <= 8*unit ? parent : best;
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("expected A09 runtime directory");
    std::string path = std::string(argv[1]) + "/900.";
    const Tree near(path+"n.128", 3), far(path+"supported", 7);
    const Bytes stream = read(path+"cal");
    std::vector<U> logs(scale);
    for (U q=1; q<scale; ++q) logs[q] = loss(q);
    std::vector<Costs> fine(4096);
    U docs=0, rows=0;
    for (size_t i=0; i<stream.size();) {
        if (!stream[i]) throw std::runtime_error("empty document");
        Wide past = 0;
        while (i<stream.size() && stream[i]) {
            U value = stream[i++], prefix=1;
            int diff = 0;
            ++rows;
            for (U bit=128; bit; bit>>=1) {
                U a = near.lookup(past, prefix), word = far.lookup(past, prefix);
                U b = word & 65535u;
                U ca = bucket(std::min(a, scale-a),16384);
                U cb = bucket(std::min(b, scale-b),16384);
                U d = (a >= 32768) != (b >= 32768);
                U addr = (d<<11) | (cb<<8) | (ca<<5) |
                         (U(std::clamp(diff+3,0,7))<<2) | (word>>16);
                const bool y = value & bit;
                for (U k=0;k<10;++k) {
                    U one = (a*weights[k] + b*(64-weights[k])) / 64;
                    fine[addr][k] += logs[y ? one : scale-one];
                }
                diff += bucket(y ? b : scale-b,32768) - bucket(y ? a : scale-a,32768);
                prefix = 2*prefix + y;
            }
            past = ((past << 8) | value) & UINT64_C(0xffffffffffffff);
        }
        for (U j=0; j<8; ++j)
            if (i>=stream.size() || stream[i++] != 0)
                throw std::runtime_error("bad terminator");
        ++docs;
    }
    if (rows != 1048576) throw std::runtime_error("unexpected calibration size");

    const auto medium = collapse<4>(fine);
    const auto coarse = collapse<8>(medium);
    const auto total = collapse<128>(coarse);
    U fixed = choose(total.at(0), 10);
    Bytes a(coarse.size()), b(medium.size()), c(fine.size());
    for (U i=0; i<a.size(); ++i) a[i] = choose(coarse[i], fixed);
    for (U i=0; i<b.size(); ++i) b[i] = choose(medium[i], a[i/8]);
    for (U i=0; i<c.size(); ++i) c[i] = choose(fine[i], b[i/4]);

    const Bytes gate = read(path+"gate");
    if (gate.size()!=c.size()) throw std::runtime_error("bad gate length");
    U errors = 0;
    for (U i=0; i<c.size(); ++i) {
        if (gate[i] == c[i]) continue;
        if (++errors <= 10)
            std::cerr << "address " << i << " got " << U(c[i]) << " expected " << U(gate[i]) << '\n';
    }
    std::cout << "{\"seed\":900,\"documents\":" << docs << ",\"bytes\":" << rows
              << ",\"fixed\":" << fixed << ",\"positions\":" << c.size()
              << ",\"mismatches\":" << errors << "}\n";
    return errors ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
