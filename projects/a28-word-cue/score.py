from train import *
from fresh import restore
from sample import natural
ALL=['base',*MODELS]
def score(k,pairs=None):
    mode='pair' if pairs is not None else 'text'
    p=W28/(k+'.in') if pairs is not None else W28/k
    if pairs is not None:write_pairs(p,pairs)
    out=W28/(k+'.q16')
    text=invoke(5,W28/'score',*baseline(),*[W28/m for m in MODELS],mode,p,out)
    n=7 if mode=='pair' else 6
    rows=[[*map(int,a[:n]),*map(float,a[n:])] for a in (s.split() for s in text.splitlines())]
    assert all(len(r)==(23 if mode=='pair' else 10) for r in rows)
    print(k,len(rows),flush=True)
    return rows,dict(sha=digest(out),n=out.stat().st_size//8)
def main():
    t=cpu()
    src=sources28(HERE28/'score.py',HERE28/'fresh.py',HERE28/'src/link.hpp',HERE28/'src/score.cpp',
          HERE28/'train.py',R28/'fresh.json',R28/'train.json',A27/'sample.py',RES/'binding.json',*PATHS)
    pinned()
    fresh=read28('fresh')
    verify(fresh['sources'])
    assert digest(DATA)==TRAIN_SHA
    compile28('score')
    cases=restore('pairs')
    raw={};logs={}
    for k,pairs in [('natural',natural(cases)),('context',natural(cases,True)),('fixed',(v for _,v in old()))]:
        raw[k],logs[k]=score(k,pairs)
    v=np.memmap(W28/'natural.q16',dtype='<u2',mode='r').reshape(-1,4)
    idx=0
    import hashlib
    sha=hashlib.sha256()
    for a,b in cases:
        n=((a[6]-a[5])+(b[6]-b[5]))*16
        if a[5]-a[4]>=21:sha.update(v[idx:idx+n].tobytes())
        idx+=n
    assert idx==len(v)
    for k in ['first','second']:
        assert digest(W28/k)==fresh['files'][k]
        raw[k],logs[k]=score(k)
    legacy=get("binding")
    for row,(_, *keys) in zip(raw['fixed'],get('binding')['pairs'],strict=True):
        for val,key in zip(row[7:11],keys,strict=True):
            assert abs(legacy['models']['many']['loss'][key]-val)<1e-12
    pinned()
    path=R28/'rows.gz'
    path.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0))
    verify(src)
    record('score',dict(sources=src,logs=logs,primary=sha.hexdigest(),sha=digest(path),cpu_ns=cpu()-t))
if __name__=='__main__':main()
