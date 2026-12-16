#pragma once
#include "tree.hpp"
#include "table.hpp"
#include <fstream>
#include <string>
#include <stdexcept>
#include <utility>
#include <type_traits>

namespace a06 {
struct Header {U magic,kind,length,sets;};
static_assert(sizeof(Header)==header_bytes);
constexpr U magic=0x36414742u;

struct Model {
    Header head{};
    Tree tree;
    Table table;
    U bytes() const {return head.kind==2? header_bytes+6*head.length:tree.bytes();}
    Q predict(U hist,U prefix) const {
        return head.kind==2 ? table.predict(hist,prefix) : tree.predict(hist,prefix);
    }

    void fit(const std::vector<Row>& rows,U budget,U kind) {
        if (kind==2) {
            table=fit_table(rows,budget);
            head={magic,kind,U(table.keys.size()),0};
        } else {
            tree=fit_tree(rows,budget,kind==1);
            head={magic,kind,U(tree.nodes.size()),U(tree.sets.size())};
        }
        if (bytes()>budget) throw std::logic_error("budget");
    }

    void save(const std::string& path) const {
        std::ofstream out(path,std::ios::binary);
        auto emit=[&](auto& a){if(!a.empty())out.write((const char*)a.data(),sizeof(a[0])*a.size());};
        out.write((const char*)&head,sizeof(head));
        if (head.kind==2) {emit(table.keys);emit(table.probs);}
        else {emit(tree.nodes);emit(tree.sets);}
        out.close();
        if(!out) throw std::runtime_error("save");
    }

    static Model load(const std::string& path) {
        Model m;
        auto& h=m.head;
        std::ifstream f(path,std::ios::binary);
        if(!f.read((char*)&h,sizeof(h)) || h.magic!=magic || h.kind>2 ||
           h.length>65536 || h.sets>8192) throw std::runtime_error("bad header");
        auto read=[&](auto& a,U n) {
            a.resize(n);
            if(n && !f.read((char*)a.data(),n*sizeof(a[0]))) throw std::runtime_error("truncated");
        };
        if (h.kind==2) {
            read(m.table.keys,h.length);read(m.table.probs,h.length);
            if(h.sets || h.length<255) throw std::runtime_error("bad table header");
            for (U i=0;i<h.length;i++) {
                if (!m.table.probs[i] || !(m.table.keys[i]>>24) ||
                    (i && m.table.keys[i-1]>=m.table.keys[i]))
                    throw std::runtime_error("invalid table data");
            }
            for(U i=1;i<=255;i++) if (!m.table.predict(0,i)) throw std::runtime_error("bad prior");
        } else {
            read(m.tree.nodes,h.length);read(m.tree.sets,h.sets);
            if (h.length<256 || (!h.kind && h.sets)) throw std::runtime_error("bad tree");
            for(U i=1;i<h.length;i++) {
                const auto& p=m.tree.nodes[i];
                if (p.child ? (p.child<=i || p.child>=h.length-1 || p.op>26 ||
                                (p.op>=24 && p.payload>=h.sets)) : !p.payload)
                    throw std::runtime_error("bad node");
            }
        }
        if(f.peek()!=EOF) throw std::runtime_error("extra bytes");
        return m;
    }
};

inline std::vector<Row> load_train(const std::string& path) {
    std::ifstream f(path,std::ios::binary);
    std::vector<Row> rows;
    std::array<uint8_t,96> piece{};
    rows.reserve(262144);
    for (int j=0;j<4096;++j) {
        if (!f.read((char*)piece.data(),96)) throw std::runtime_error("short sample");
        U hist=0;
        for (U i=29;i<96;i++) {
            if (!piece[i]) throw std::runtime_error("unexpected NUL");
            if (i>=32) rows.push_back({hist,piece[i]});
            hist=next_hist(hist,piece[i]);
        }
    }
    if(f.peek()!=EOF) throw std::runtime_error("extra data");
    return rows;
}
} // a06
