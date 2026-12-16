// Independent per-document filter. Read one question per stdin line; emit
// one binary flag per framed source document. No automaton or training data writes.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Word = uint64_t;
unsigned char ascii_lower(unsigned char c) {
    return c >= 'A' && c <= 'Z' ? c + 32 : c;
}

struct Pattern {
    Word key;
    std::string raw, lower;
};

unsigned slot(Word key) {
    return unsigned((key * UINT64_C(0x9e3779b97f4a7c15)) >> 48);
}

class Filter {
    std::array<int,65536> head{};
    std::vector<Pattern> list;
    std::vector<int> previous;
    void put(const std::string& raw) {
        if (raw.size() < 8) throw std::runtime_error("expected minimum 8-byte question");
        std::string lower = raw;
        for (auto& c : lower) c = char(ascii_lower(c));
        Word key = 0;
        for (int i=0; i<8; ++i) key = key*256 + static_cast<unsigned char>(lower[i]);
        unsigned h = slot(key);
        previous.push_back(head[h]);
        list.push_back({key,raw,lower});
        head[h] = int(list.size());
    }
public:
    explicit Filter(std::istream& in) {
        std::string q;
        while (std::getline(in,q)) {
            if (q.size() < 16) put(q);
            else for (size_t i=0; i+16 <= q.size(); ++i) put(q.substr(i,16));
        }
        if (list.empty()) throw std::runtime_error("no patterns");
    }

    unsigned flags(const std::string& doc) const {
        unsigned hits = 0;
        Word key = 0;
        // Last eight folded bytes identify candidate prefixes. Recheck all
        // bytes, including the suffix, and preserve combined flags.
        for (size_t i=0; i<doc.size(); ++i) {
            key = key*256 + ascii_lower(doc[i]);
            if (i<7) continue;
            for (int j=head[slot(key)]; j; j=previous[j-1]) {
                const auto& p = list[j-1];
                const size_t begin = i-7;
                if (key!=p.key || begin+p.lower.size()>doc.size()) continue;
                const auto* start = doc.data()+begin;
                if (!std::equal(p.lower.begin(),p.lower.end(),start,
                                [](char a, char b){return a==ascii_lower(b);})) continue;
                if (p.raw.size()<16) hits |= 4;
                else {
                    hits |= 2;
                    if (std::equal(p.raw.begin(),p.raw.end(),start)) hits |= 1;
                }
            }
            if (hits==7) break;
        }
        return hits;
    }
};
}

int main(int argc,char** argv) try {
    if (argc != 2) throw std::runtime_error("expected one stream file");
    std::ios::sync_with_stdio(false);
    Filter filter(std::cin);
    std::ifstream raw(argv[1],std::ios::binary);
    if (!raw) throw std::runtime_error("cannot open stream");
    std::string doc;
    while (std::getline(raw,doc,'\0')) {
        if (doc.empty() || raw.eof()) throw std::runtime_error("empty or incomplete document");
        for (unsigned i=1;i<8;++i) if (raw.get()!=0) throw std::runtime_error("bad separator");
        std::cout.put(char(filter.flags(doc)));
    }
    if (raw.bad() || !raw.eof() || !std::cout) throw std::runtime_error("I/O failure");
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
