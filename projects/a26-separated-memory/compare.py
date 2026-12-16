from lab import *
NAMES=['single','multi','one','many']

def analyze(entries,rows):
    groups=defaultdict(lambda:np.zeros((3,5)))
    for (s,d,x,n),row in zip(entries,rows,strict=True):
        a=np.array(row).reshape(3,5)
        assert a[:,0].sum()==n and np.isfinite(a).all()
        groups[s]+=a
    pool=np.array(list(groups.values()))
    counts=pool.sum(axis=0)
    output={}
    for tag,r in zip(('none','same','conflict','all'),[*counts,counts.sum(axis=0)]):
        output[tag]=dict(zip(['bytes']+NAMES,[int(r[0]),*(r[1:]/r[0]).tolist()]))
    n=len(groups)
    assert n==1536
    by=pool.sum(axis=1)
    deltas=by[:,[1,1,3]]-by[:,[3,4,4]]
    rng=np.random.default_rng(2601)
    samples=[]
    for i in range(100):
        idx=rng.integers(0,n,(100,n))
        samples.extend(deltas[idx].sum(axis=1)/by[idx,0].sum(axis=1)[:,None])
    intervals=np.percentile(samples,[2.5,97.5],axis=0)
    effects={}
    for i,key in enumerate(['one','many','additional']):
        ci=intervals[:,i].tolist()
        delta=float(deltas[:,i].sum()/by[:,0].sum())
        c=output['conflict']
        gain=c['single' if i<2 else 'one']-c['one' if i==0 else 'many']
        passed=ci[0]>0 and (delta>=.002 if i==2 else delta>=.003 and gain>=.01)
        effects[key]=dict(delta=delta,ci=ci,conflict=gain,passed=passed,wins=int(sum(deltas[:,i]>0)))
    one,many,add=(effects[k]['passed'] for k in effects)
    selected='many' if many and (not one or add) else 'one' if one else None
    return dict(effects=effects,groups=output,selected=selected)

def main():
    t=cpu()
    src=bind(*common(),HERE/'compare.py',HERE/'src/compare.cpp',RES/'setup.json',R/'gates.json')
    check('gates','single.gate','multi.gate')
    check('small_tree','tree.512')
    info=pin('setup','one.gate','many.gate','extra')
    assert digest(RES/'extra.gz')==info['sha']
    entries=json.loads(gzip.decompress((RES/'extra.gz').read_bytes()))
    build('compare26',HERE/'src/compare.cpp')
    raw=invoke(9,'compare26',D/'tree.512',D/'single.gate',D/'multi.gate','one.gate','many.gate','extra')
    rows=[list(map(float,line.split())) for line in raw.splitlines()]
    agg=analyze(entries,rows)
    path=RES/'small.gz'
    path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    verify(src)
    put('small',dict(sources=src,sha=digest(path),**agg,cpu_ns=cpu()-t))
    print(agg)
if __name__=='__main__':main()
