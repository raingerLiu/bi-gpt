from common25 import *
import numpy as np

def manifest():
    p=R/'segments.gz'
    assert digest(p)==load('data')['sha']
    return json.loads(gzip.decompress(p.read_bytes()))

def stats(sets,arms,seed):
    per=defaultdict(lambda:np.zeros((3,len(arms)+1)))
    entries=manifest()
    for key,raw in sets.items():
        for row,(s,d,o,n) in zip(raw,entries[key],strict=True):
            arr=np.asarray(row[:3*(len(arms)+1)]).reshape(3,-1)
            assert arr[:,0].sum()==n and np.isfinite(arr).all()
            per[s]+=arr
    totals=np.array(list(per.values()))
    groups=totals.sum(axis=0)
    pooled=totals.sum(axis=1)
    by={}
    for label,values in zip(('none','same','conflict','all'),[*groups,groups.sum(axis=0)]):
        by[label]={'bytes':int(values[0]),**dict(zip(arms,(values[1:]/values[0]).tolist()))}
    a=arms.index('single')+1
    b=arms.index('multi')+1
    diff=pooled[:,a]-pooled[:,b]
    n=len(per)
    rng=np.random.default_rng(seed)
    boot=[]
    for _ in range(100):
        ids=rng.integers(0,n,(100,n))
        boot.extend(diff[ids].sum(axis=1)/pooled[ids,0].sum(axis=1))
    lo,hi=np.percentile(boot,[2.5,97.5])
    delta=diff.sum()/pooled[:,0].sum()
    return dict(groups=by,sources=n,wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                delta=float(delta),ci=[float(lo),float(hi)],seed=seed)

def raw_file(name,sets):
    p=R/(name+'.gz')
    p.write_bytes(gzip.compress(json.dumps(sets,separators=(',',':')).encode(),mtime=0))
    return digest(p)
