// A08 exact 64-byte overlap audit. Build with c++ -std=c++17 -O3.
// Usage: overlap stream.bin fragments.bin development.bin
// stdout: text_bytes has_fragment_match has_first_MiB_match has_stream_match
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<unsigned char>;
constexpr size_t width = 64, fragment = 96, first = 1u << 20;
constexpr unsigned short_hit = 1, first_hit = 2, full_hit = 4;

Bytes read_bytes(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) throw std::runtime_error("empty or missing input");
    Bytes data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(data.data()), data.size()))
        throw std::runtime_error("short read");
    return data;
}

struct Doc {
    size_t start, length, body_offset;
};

std::vector<Doc> split(const Bytes& data) {
    std::vector<Doc> docs;
    size_t start = 0, offset = 0;
    while (start < data.size()) {
        size_t end = start;
        while (end < data.size() && data[end]) ++end;
        if (start == end || data.size() - end < 8) throw std::runtime_error("invalid document");
        for (size_t i = 0; i < 8; ++i)
            if (data[end+i]) throw std::runtime_error("invalid separator");
        docs.push_back({start, end-start, offset});
        offset += end-start;
        start = end+8;
    }
    return docs;
}

template<class Visit>
void windows(const unsigned char* data, size_t length, Visit visit) {
    if (length < width) return;
    // Polynomial hash modulo 2^64. The table always verifies the full bytes.
    constexpr uint64_t base = 1000003;
    constexpr uint64_t scale = [] {
        uint64_t x = 1;
        for (size_t k = 0; k < width; ++k) x *= base;
        return x;
    }();
    uint64_t h = 0;
    for (size_t k = 0; k < width; ++k) h = h*base + data[k];
    visit(h, 0);
    for (size_t i = width; i < length; ++i) {
        h = h*base + data[i] - scale*data[i-width];
        visit(h, i+1-width);
    }
}

// Each distinct development window has exactly one slot, regardless of the
// number of documents containing it. Replaying the development documents at
// the end avoids a Cartesian product of repeated training and evaluation hits.
class Index {
    struct Slot {
        uint64_t hash = 0;
        uint32_t pos_plus_one = 0;
        unsigned char hits = 0;
    };
    const Bytes& dev;
    std::vector<Slot> table;

    Slot& find(uint64_t h, const unsigned char* ptr) {
        const size_t mask = table.size()-1;
        size_t j = ((h ^ (h >> 32)) * UINT64_C(0x9e3779b97f4a7c15) >> 13) & mask;
        while (table[j].pos_plus_one) {
            auto& entry = table[j];
            if (entry.hash == h && !std::memcmp(dev.data()+entry.pos_plus_one-1, ptr, width))
                break;
            j = (j+1) & mask;
        }
        return table[j];
    }

public:
    Index(const Bytes& data, const std::vector<Doc>& docs) : dev(data) {
        if (data.size() >= std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("development input too large");
        size_t capacity = 2;
        while (capacity < data.size()+data.size()/2) capacity *= 2;
        table.resize(capacity);
        for (auto d : docs) {
            windows(dev.data()+d.start, d.length, [&](uint64_t h, size_t i) {
                const size_t pos = d.start+i;
                auto& slot = find(h, dev.data()+pos);
                if (!slot.pos_plus_one) slot = {h, uint32_t(pos+1), 0};
            });
        }
    }

    void observe(const unsigned char* data, size_t length, bool stream, size_t body_offset) {
        windows(data, length, [&](uint64_t h, size_t i) {
            auto& slot = find(h, data+i);
            if (!slot.pos_plus_one) return;
            slot.hits |= stream ? full_hit : short_hit;
            if (stream && body_offset + i + width <= first) slot.hits |= first_hit;
        });
    }

    unsigned hits(Doc d) {
        unsigned result = 0;
        const auto* start = dev.data() + d.start;
        windows(start, d.length, [&](uint64_t h, size_t i) {
            result |= find(h, start+i).hits;
        });
        return result;
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("expected stream, fragments, development");
    const auto stream = read_bytes(argv[1]);
    const auto pieces = read_bytes(argv[2]);
    const auto dev = read_bytes(argv[3]);
    if (pieces.size() % fragment) throw std::runtime_error("partial fragment");
    const auto sources = split(stream);
    const auto documents = split(dev);
    Index index(dev, documents);
    for (size_t i = 0; i < pieces.size(); i += fragment)
        index.observe(pieces.data()+i, fragment, false, 0);
    for (auto d : sources)
        index.observe(stream.data()+d.start, d.length, true, d.body_offset);
    for (auto d : documents) {
        const unsigned flags = index.hits(d);
        std::cout << d.length << ' ' << bool(flags & short_hit) << ' '
                  << bool(flags & first_hit) << ' ' << bool(flags & full_hit) << '\n';
    }
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "overlap: " << e.what() << '\n';
    return 2;
}
