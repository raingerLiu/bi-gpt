#pragma once
#include "long.hpp"
namespace a16 {
using namespace a15;
inline bool repeated(const Memory& mem){
    if(mem.pos<11 || Byte(mem.h)!=Byte(mem.h>>8)) return false;
    Byte x=mem.previous(1);
    for(U i=3;i<=11;i++) if(mem.previous(i)!=x) return false;
    return true;
}
}
