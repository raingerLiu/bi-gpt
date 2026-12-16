"""Diagnostic on frozen predictions. Same 11-byte tail pairs as A18."""
from qa import *
from itertools import combinations
from probe import ARMS,verify_models
DEV=ROOT/'data/processed/fineweb/dev.bin'
DEV_HASH='0a1fa2b40938885c906aaf3501ecaf5659ae98b0fc94fccc4943ee1b69bcb1c0'
def prompt(x):return ('Q: '+x['q']+'\nA: ').encode()
def main():
    t=cpu()
    assert digest(DEV)==DEV_HASH
    src=bind(*model_files(),HERE/'binding.py',HERE/'probe.py',HERE/'src/probe.cpp',HERE/'qa.py',RES/'probe.json',*PATHS)
    verify_models(ARMS)
    pairs=[]
    data=bank()
    cases={}
    for k,qs in data.items():
        for a,b in combinations(qs,2):
            if prompt(a)[-11:]!=prompt(b)[-11:] or a['answers'][0].lower()==b['answers'][0].lower():continue
            keys=[]
            for q in [a,b]:
                for answer in [a,b]:
                    ident=q['id']+'/'+answer['id']
                    keys.append(ident)
                    cases[ident]=[prompt(q),answer['answers'][0].encode()]
            pairs.append([k,*keys])
    assert sum(x[0] in ('reverse','comp') for x in pairs)==1655
    (OUT/'teacher').write_bytes(b''.join(p+a+SEP for p,a in cases.values()))
    out={}
    for m in ARMS:
        model=OUT/m
        p=setup_equal() if m=='one' else setup(m)
        (p/'audit.cpp').write_text((HERE/'src/probe.cpp').read_text())
        build(p/'audit',p/'audit.cpp')
        paths=model_args(m)
        def score(path):
            invoke(7,model/'audit',*paths[:3],paths[-1],path,'raw.q16')
            return np.fromfile(OUT/'raw.q16',dtype='<u2').reshape(-1,8)
        vals=score('teacher')
        at=0
        loss={}
        for key,(prompt_text,answer) in cases.items():
            at+=len(prompt_text)
            loss[key]=float(8*(16-np.log2(vals[at:at+len(answer)].astype(np.float64)).mean()))
            at+=len(answer)
        assert at==len(vals)
        effects={}
        for g in data:
            v=np.array([(loss[yx]-loss[xx],loss[xy]-loss[yy]) for k,xx,xy,yx,yy in pairs if k==g])
            if not len(v):continue
            effects[g]=dict(n=len(v),both=int((v>0).all(1).sum()),inverted=int((v<0).all(1).sum()),
                            tied=int((v==0).all(1).sum()),mean=float(v.mean()))
        dev=score(DEV)
        assert len(dev)==DEV.stat().st_size-605*8
        out[m]=dict(dev_bpb=float(8*(16-np.log2(dev.astype(np.float64)).mean())),dev_bytes=len(dev),
                    summary=effects,loss=loss)
        print(m,out[m]['dev_bpb'],effects,flush=True)
    verify_models(ARMS)
    verify(src)
    put('binding',dict(sources=src,dev=DEV_HASH,pairs=pairs,models=out,cpu_ns=cpu()-t))
if __name__=='__main__':main()
