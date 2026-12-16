"""All arms use the same frozen model bytes as the pilot and paired controls."""
from common import *
from score import aggregate
import gzip
import numpy as np

LIMITS={'big':.01,'short':.005,'null':.005}


def documents():
    path=RES/'score.json.gz'
    assert digest(path)==load('score')['sha']
    trials=json.loads(gzip.decompress(path.read_bytes()))
    d={(t['seed'],t['group']):t['docs'] for t in trials}
    assert len(d)==len(trials)==8
    return d


def audit(records):
    info=json.loads(run(5,sys.executable,'-B',HERE/'tests/replay.py','--full'))
    for k,h in info['sha256'].items():
        assert digest((OLD if '.64.' in k else OUT)/k)==h
    gaps=[]
    for item in info['checks']:
        row=records[item['seed'],item['group']][item['index']]
        n=sum(z[1] for z in row)
        assert n==item['bytes']
        for j,k in enumerate(ARMS):gaps.append(abs(sum(z[5+j] for z in row)-item[k])/n)
        for j,k in enumerate(['long','short']):
            assert item['found_'+k]==sum(z[1] for z in row if z[0]&(1<<j))
            assert item['hits_'+k]==sum(z[2+j] for z in row)
    assert len(gaps)==96 and max(gaps)<1e-9
    return dict(**info,max_error=max(gaps),readings=len(gaps))


def summary(records,group):
    x=[records[s,group] for s in SEEDS]
    meta=load('data')['hold'] if group=='hold' else read(A14/'results/data.json')['groups']['dev']
    w=np.array([[sum(b[1] for b in doc) for doc in docs] for docs in x])
    n,d=w.shape
    assert np.all(w==w[0]) and d==meta['docs'] and w[0].sum()==meta['size']
    loss=np.array([[[sum(b[5+j] for b in doc) for j in range(len(ARMS))] for doc in docs] for docs in x])
    keep=np.ones_like(w,dtype=bool)
    for i,s in enumerate(SEEDS):
        keep[i,load('data')['overlap'][group][str(s)]]=False
    trim=np.arange(d)!=w[0].argmax()
    rng=np.random.default_rng(15000+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    norm=n*(dw@w[0])
    tests={}
    for j,arm in enumerate(ARMS):
        if arm=='long':continue
        diff=loss[:,:,j]-loss[:,:,ARMS.index('long')]
        scores=diff.sum(1)/meta['size']
        draws=((sw@diff)*dw).sum(1)/norm
        tests[arm]=dict(mean=float(scores.mean()),by_seed=scores.tolist(),wins=int((scores>0).sum()),
                 macro=float((diff/w).mean()),trim=float(diff[:,trim].sum()/w[:,trim].sum()),
                 clean=float(((diff*keep).sum(1)/(w*keep).sum(1)).mean()),
                 ci=np.quantile(draws,[.025,.975]).tolist())
    stats=[aggregate(t) for t in x]
    parts={}
    for k in stats[0]:
        r=[t[k] for t in stats]
        total=sum(v['n'] for v in r)
        parts[k]=dict(n=total,fraction=total/(n*meta['size']),
             rates=[sum(v['hits'][j] for v in r)/total for j in range(3)],
             bpb={a:sum(v[a] for v in r)/n for a in ARMS},
             contribution={a:sum((v[a]-v['long'])*v['n'] for v in r)/(n*meta['size']) for a in ARMS})
    return dict(**meta,excluded=(~keep).sum(1).tolist(),parts=parts,tests=tests)


def main():
    start=cpu()
    for name in ['score','pilot','data','fit','pilot-fit']:verify(load(name)['sources'])
    src=hashes([HERE/'analyze.py',HERE/'tests/replay.py',A14/'tests/replay.py',A11/'tests/replay.py',
                RES/'score.json',RES/'data.json'])
    records=documents()
    check=audit(records)
    groups={g:summary(records,g) for g in ['hold','dev']}
    tests={}
    for k,limit in LIMITS.items():
        h=groups['hold']['tests'][k]
        ok=h['mean']>=limit and h['wins']==4 and h['ci'][0]>0 and all(min(g['tests'][k][x]
            for x in ['mean','macro','trim','clean'])>0 for g in groups.values())
        tests[k]=dict(passed=ok,threshold=limit)
        print(k,h,ok)
    verify(src)
    save('summary',dict(sources=src,groups=groups,audit=check,tests=tests,
                        text_passed=all(t['passed'] for t in tests.values()),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
