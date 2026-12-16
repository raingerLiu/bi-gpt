#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace a06 {
using U = uint32_t;
using Q = uint16_t;
using Big = uint64_t;
struct Row { U hist; U byte; };
constexpr U scale = 65536;
constexpr U history = 0x00ffffff;
constexpr U header_bytes = 16;
constexpr U next_hist(U hist, U c) { return ((hist << 8) | c) & history; }

// Only training uses integer division. Both predictors emit a Q16 numerator.
inline Q fraction(Big a, Big b) {
    return Q(std::clamp<Big>(((a << 16) + (b >> 1)) / b, 1, scale-1));
}
inline Q prior(U ones, U n) {
    return fraction((Big(ones) << 1) + 1, (Big(n) << 1) + 2);
}
inline Q posterior(U ones, U n, U parent) {
    const Big total = Big(n)+8;
    return Q(std::clamp<Big>(((Big(ones)<<16) + (Big(parent)<<3) + (total>>1))/total,1,scale-1));
}
}  // namespace a06
