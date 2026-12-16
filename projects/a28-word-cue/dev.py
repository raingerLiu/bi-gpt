"""Historical development data only, kept apart from the new holdouts."""
from score import *
def main():
    t=cpu()
    src=sources28(HERE28/'dev.py',HERE28/'src/score.cpp',HERE28/'src/link.hpp',R28/'train.json',RES/'binding.json')
    assert digest(DEV)==DEV_HASH
    pinned()
    compile28('score')
    out=W28/'dev.q16'
    text=invoke(9,W28/'score',*baseline(),*[W28/m for m in MODELS],'text',DEV,out)
    a=np.array([list(map(float,line.split())) for line in text.splitlines()])
    assert len(a)==605 and int(a[:,0].sum())==get('binding')['models']['many']['dev_bytes']
    total=a.sum(0)
    bpb=dict(zip(ALL,(total[6:]/total[0]).tolist()))
    assert abs(bpb['base']-get('binding')['models']['many']['dev_bpb'])<1e-9
    print(bpb)
    pinned()
    verify(src)
    record('dev',dict(sources=src,sha=digest(out),dev=DEV_HASH,bpb=bpb,n=int(total[0]),cpu_ns=cpu()-t))
if __name__=='__main__':main()
