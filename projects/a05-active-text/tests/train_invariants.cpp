#include "../src/learner.hpp"
#include <cassert>
#include <cstdio>

int main(){
    using namespace a05;
    // Extreme covariances: two constant halves. No positive split gain in the first.
    Learner tree;
    Sample sample{};
    for(U i=0;i<1024;++i) tree.update(sample);
    sample.visible.fill(255);
    sample.hidden.fill(255);
    for(U i=0;i<1024;++i) tree.update(sample);
    for(U i=0;i<roots;++i) {
        assert(tree.nodes[i].child);
        const U k=tree.nodes[i].child;
        assert(tree.nodes[k].zero==65536 && !tree.nodes[k].one);
        assert(tree.nodes[k+1].one==65536 && !tree.nodes[k+1].zero);
    }
    const U score=tree.disagreement(sample.visible);
    sample.hidden.fill(0);
    assert(tree.disagreement(sample.visible)==score);
    puts("PASS high-count split and prefix-only disagreement");
}
