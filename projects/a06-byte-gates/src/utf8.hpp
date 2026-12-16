#pragma once
#include <cstdint>

// A byte-prefix trie with a two-bit set of admissible next decisions.
// 0..3: maximum codepoint length at the end of the output. 4..8: continuations.
struct Utf8 {
    uint8_t choices[9][256]{};
    unsigned pending=0, continuation=4;
    Utf8() {
        for(unsigned k=0;k<4;++k) {
            allow(k,0,127);
            if(k>=1) allow(k,194,223);
            if(k>=2) allow(k,224,239);
            if(k>=3) allow(k,240,244);
        }
        allow(4,128,191);
        allow(5,160,191); // E0
        allow(6,128,159); // ED
        allow(7,144,191); // F0
        allow(8,128,143); // F4
    }
    void allow(unsigned state,unsigned lo,unsigned hi) {
        for(unsigned v=lo;v<=hi;++v)
            for(unsigned r=256+v; r>1; r>>=1) choices[state][r>>1]|=1u<<(r&1);
    }
    unsigned state(unsigned remain) const {
        return pending?continuation:(remain>=4?3:remain-1);
    }
    void accept(unsigned c) {
        if (pending) {--pending;continuation=4;return;}
        pending=c<128?0:c<224?1:c<240?2:3;
        continuation=c==224?5:c==237?6:c==240?7:c==244?8:4;
    }
};
static_assert(sizeof(Utf8::choices)==2304);
