"""Independent replay of fixed point odds and packed cue banks."""
from kit import *
sys.path.insert(0,str(A17/'tests'))
import replay as rp
from math import fsum
import numpy as np
import gzip


def scalar(doc,models,weights):
    tree,gate,table,nets=models
    costs=[[] for _ in range(6)]
    index={}
    for i,y in enumerate(doc):
        past=doc[max(i-64,0):i]
        skip=i>=11 and past[-11:]==past[-1:]*11
        base=rp.baseline(tree,gate,table,past,y,index,i,doc,skip)
        keys={k:rp.features(past,k=='far') for k in nets}
        for bit,a in enumerate(base):
            prefix=(256+y)>>(8-bit)
            label=(y>>(7-bit))&1
            q=a if label else 65536-a
            updates=[]
            for k,(w,steps) in nets.items():
                delta=quant=0
                if not skip and i>=8:
                    for j,key in enumerate(keys[k]):
                        if key is None or not steps[j]:continue
                        h=rp.hash32(key^(prefix<<24)^(prefix<<9)^prefix)
                        addr=j*rp.BANK+h%rp.BANK
                        delta+=w[addr]<<steps[j]
                        code=((weights[addr]>>4) if k=='far' else (weights[addr]&15))
                        quant+=([0,2,5,9,15,24,38,64][code&7]*(-1 if code>7 else 1))<<steps[j]
                updates.extend([delta,quant])
            f,qf,n,qn=updates
            for v,x in enumerate([0,f,n,qn,qn+qf,f+n]):
                value=q if x==0 else rp.INVERSE[4096+max(-4096,min(4096,rp.LOGITS[q]+max(-1024,min(1024,x))))]
                costs[v].append(rp.a11.LOSS[value if label else 65536-value])
    return [fsum(v) for v in costs]


def main():
    start=cpu()
    src=src18(P/'audit_scores.py',A17/'tests/replay.py',A15/'tests/replay.py',A14/'tests/replay.py',
              A11/'tests/replay.py',R/'fit.json',LOG/'fit.json')
    hashes_in={}
    rows=[]
    code=np.arange(-128,128,dtype=np.int32)
    idx=np.argmin(abs(abs(code[:,None])-np.array([0,2,5,9,15,24,38,64])),axis=1)
    lookup=(idx+8*((idx>0)&(code<0))).astype(np.uint8)
    for s in SEEDS:
        check17(s,get17('fit')['trials'][s-900])
        path=OUT18/f'{s}.pack'
        assert digest(path)==read18('fit')['trials'][str(s)]['sha']
        hashes_in[path.name]=digest(path)
        models=rp.load(s,hashes_in)
        weights=path.read_bytes()
        net=models[-1]
        assert weights[-8:]==net['near'][1]+net['far'][1]
        packed=np.frombuffer(weights[:-8],dtype=np.uint8)
        for k in ['near','far']:
            w=np.asarray(net[k][0]).astype(np.int16)
            assert (lookup[w+128]==(packed&15 if k=='near' else packed>>4)).all()
        if s in [900,903]:
            for g in ['dev','hold']:
                for i,doc in rp.selected(g):
                    scores=scalar(doc,models,weights)
                    rows.append(dict(seed=s,group=g,index=i,n=len(doc),scores=scores[:6]))
    verify(src)
    save18('audit',dict(sources=src,models=hashes_in,rows=rows,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
