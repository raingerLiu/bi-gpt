"""Assess both predeclared comparisons on the same new set of documents."""
from kit import *
import numpy as np

REQ={'far':{'base':.005,'near':.005,'shuffle17':0.0},
     'joint':{'base':.015,'near':.002,'shuffle':0.0},'near':{'base':.015}}


def records():
    src=[get17('score'),read18('score')]
    tables=[]
    for f in src:
        verify(f['sources'])
        d={(r['seed'],r['group']):r for r in f['trials']}
        assert len(d)==len(f['trials'])==8
        tables.append(d)
    return tables


def summarize(g,a,b):
    first=np.array([a[s,g]['docs'] for s in SEEDS])
    second=np.array([b[s,g]['docs'] for s in SEEDS])
    w=second[:,:,0]
    assert np.all(w==first[:,:,0]) and np.all(w==w[0])
    assert np.allclose(first[:,:,2],second[:,:,1],rtol=0,atol=1e-8)
    assert np.allclose(first[:,:,4],second[:,:,2],rtol=0,atol=1e-8)
    n,d=w.shape
    drop=get17('data')['overlap'][g]
    mask=np.ones_like(w,dtype=bool)
    for j,s in enumerate(SEEDS):mask[j,drop[str(s)]]=False
    trim=np.arange(d)!=w[0].argmax()
    rng=np.random.default_rng(18000+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    den=n*(dw@w[0])
    losses=dict(base=second[:,:,1],near=second[:,:,2],quant=second[:,:,3],joint=second[:,:,4],
                shuffle=second[:,:,5],full=second[:,:,6],far=first[:,:,3],shuffle17=first[:,:,5],
                slice=first[:,:,6],word=first[:,:,7])
    tests={}
    for candidate,controls in REQ.items():
        tests[candidate]={}
        for k in controls:
            diff=losses[k]-losses[candidate]
            x=diff.sum(1)/w.sum(1)
            draws=((sw@diff)*dw).sum(1)/den
            tests[candidate][k]=dict(mean=float(x.mean()),by_seed=x.tolist(),wins=int((x>0).sum()),
                macro=float((diff/w).mean()),trim=float(diff[:,trim].sum()/w[:,trim].sum()),
                clean=float(((diff*mask).sum(1)/(w*mask).sum(1)).mean()),
                ci=np.quantile(draws,[.025,.975]).tolist())
    scores={k:float(v.sum()/w.sum()) for k,v in losses.items()}
    pairs={}
    for label in a[900,g]['groups']:
        entries=[a[s,g]['groups'][label] for s in SEEDS]
        row0=entries[0]
        pairs[label]=dict(n=[e['n'] for e in entries])
        for name in row0:
            if name=='n':continue
            vals=[e[name] for e in entries]
            pairs[label][name]={k:sum(v[k] for v in vals)/(n if k in ('bpb','swap') else 1)
                                for k in vals[0]}
    for name in b[900,g]['cue']:
        vals=[b[s,g]['cue'][name] for s in SEEDS]
        pairs['clean']['packed_'+name]={k:sum(v[k] for v in vals)/(n if k=='bpb' else 1) for k in vals[0]}
    shifts={}
    for arm in ['far','joint']:
        gaps=[]
        for s in SEEDS:
            if arm=='far':
                t=a[s,g]['groups']['clean']
                p,q=t['cut_far'],t['cut_exchange']
            else:
                t=b[s,g]['cue']
                p,q=t['joint'],t['exchange']
            gaps.append(dict(seed=s,gap=q['bpb']-p['bpb'],joint=p['joint'],reverse=p['reverse']))
        shifts[arm]=gaps
    return dict(docs=d,size=int(w[0].sum()),tests=tests,scores=scores,pairs=pairs,shifts=shifts,
                excluded=(~mask).sum(1).tolist())


def main():
    start=cpu()
    src=src18(P/'analyze18.py',R/'audit.json',R/'score.json',LOG/'score.json',LOG/'data.json')
    a,b=records()
    err=[]
    for r in read18('audit')['rows']:
        key=r['seed'],r['group']
        x=a[key]['docs'][r['index']]
        y=b[key]['docs'][r['index']]
        assert x[0]==y[0]==r['n']
        err.extend(abs(c-d)/r['n'] for c,d in zip([*x[2:5],*y[3:5],y[6]],r['scores'],strict=True))
    assert len(err)==96 and max(err)<1e-9
    groups={g:summarize(g,a,b) for g in ['dev','hold']}
    tests={}
    h=groups['hold']
    for k,conditions in REQ.items():
        gates={}
        for control,threshold in conditions.items():
            t=h['tests'][k][control]
            gates[control]=t['mean']>=threshold and t['wins']==4 and t['ci'][0]>0 and all(
                min(v['tests'][k][control][m] for m in ('mean','clean','trim','macro'))>0 for v in groups.values())
        if k!='near':
            gates['pairs']=all(r['gap']>=.01 and r['joint']>r['reverse'] for r in h['shifts'][k])
        tests[k]=dict(gates=gates,passed=all(gates.values()))
    print(tests,h['scores'],h['tests']['joint'],h['shifts'])
    verify(src)
    save18('summary',dict(groups=groups,sources=src,checks=len(err),error=max(err),tests=tests,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
