"""Independent scalar replay of the full intervention, paired statistics."""
from support import *
import numpy as np
import math,gzip,re
sys.path.insert(0,str(A15/'tests'))
import replay as rp
from replay import a11

LIMITS={'big':.01,'short':.005,'null':.005}


def audit(records,stable):
    out=[]
    sites={}
    for g,p in [('dev',OLD/'dev.eval'),('hold',DIR/'hold.eval'),('previous',OUT/'hold.eval')]:
        sites[g]=[]
        for j,doc in enumerate(p.read_bytes().split(bytes(8))[:-1]):
            index={}
            positions=[]
            if re.search(rb'(.)\1{10}.',doc,re.S):
                for i,y in enumerate(doc):
                    matches=a11.matches(doc,i,index)
                    if i>=11 and doc[i-11:i]==doc[i-1:i]*11:
                        positions.append((doc[i-11:i],y,a11.winner(matches,8192)))
            if positions:sites[g].append((j,positions))
    for s in SEEDS:
        trees,tables=rp.load_models(s,{})
        tree,gate=trees['small']
        for x,v in enumerate(stable[s-900]):
            assert a11.local(tree,int.from_bytes(bytes([x])*7,'big'),x)==v
        for g,groups in sites.items():
            total=0
            errors=[]
            for j,seq in groups:
                v=records[s,g][j]
                assert len(seq)==v[1]
                total+=len(seq)
                before=after=0
                for prompt,y,hint in seq:
                    h=int.from_bytes(prompt[-7:],'big')
                    fp=rp.mix(h^rp.mix(int.from_bytes(prompt[:4],'big')))
                    raw=a11.local(tree,h,y)
                    probs,bins=rp.base_bits(raw,y,hint,gate)
                    a=rp.get_candidate(tables['long'],fp,hint)
                    before+=rp.table_bits(probs,bins,y,a,tables['long'][1])
                    after+=sum(a11.LOSS[x] for x in raw)
                errors.extend([abs(before-v[3]),abs(after-v[4])])
            assert total==sum(t[1] for t in records[s,g]) and max(errors)<1e-9
            out.append(dict(seed=s,group=g,sites=total,docs=len(groups),max_bits=max(errors)))
    return out


def summary(records,g):
    r=np.array([records[s,g] for s in SEEDS],float)
    w=r[:,:,0]
    assert np.all(r[:,:,:3]==r[0,:,:3])
    n,d=w.shape
    trim=np.arange(d)!=np.argmax(w[0])
    source=get('data') if g!='previous' else load('data')
    keep=np.ones_like(w,dtype=bool)
    for i,s in enumerate(SEEDS):
        keep[i,source['overlap']['hold' if g=='previous' else g][str(s)]]=False
    rng=np.random.default_rng(16000+d+(g=='previous'))
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    norm=n*(dw@w[0])
    bpb={}
    tests={}
    for j,k in enumerate(ARMS+['fix'],5):
        bpb[k]=float(r[:,:,j].sum()/w.sum())
        if k not in (*LIMITS,'long'):continue
        diff=r[:,:,j]-r[:,:,-1]
        draws=((sw@diff)*dw).sum(1)/norm
        x=diff.sum(1)/w.sum(1)
        tests[k]=dict(mean=float(x.mean()),wins=int((x>0).sum()),by_seed=x.tolist(),
            clean=float(((diff*keep).sum(1)/(w*keep).sum(1)).mean()),macro=float((diff/w).mean()),
            trim=float(diff[:,trim].sum()/w[:,trim].sum()),ci=np.quantile(draws,[.025,.975]).tolist())
    return dict(size=int(w[0].sum()),docs=d,bpb=bpb,tests=tests,marked=int(r[0,:,1].sum()),
                continued=int(r[0,:,2].sum()),rare_bpb=(r[:,:,3:5].sum((0,1))/r[:,:,1].sum()).tolist(),
                excluded=(~keep).sum(1).tolist())


def main():
    start=cpu()
    for k in ['data','sampling','measure','qa']:verify(get(k)['sources'])
    src=sources(NODE/'review.py',A15/'tests/replay.py',A14/'tests/replay.py',A11/'tests/replay.py',
                RESULT/'measure.json',RESULT/'sampling.json',RESULT/'qa.json',RESULT/'data.json')
    p=RESULT/'docs.json.gz'
    m=get('measure')
    assert digest(p)==m['sha'] and m['arms']==ARMS+['fix']
    records={(t['seed'],t['group']):t['docs'] for t in json.loads(gzip.decompress(p.read_bytes()))}
    checks=audit(records,m['stable'])
    groups={k:summary(records,k) for k in ['hold','dev','previous']}
    tests={}
    for k,limit in LIMITS.items():
        v=groups['hold']['tests'][k]
        passed=v['mean']>=limit and v['wins']==4 and v['ci'][0]>0 and all(
            min(g['tests'][k][j] for j in ['mean','macro','trim','clean'])>0 for g in groups.values())
        tests[k]=dict(threshold=limit,passed=passed)
    ok=all(v['passed'] for v in tests.values()) and groups['hold']['tests']['long']['mean']>=-.001
    print(tests,groups['hold'])
    stable=[max((math.prod(q)/2**128,j) for j,q in enumerate(v)) for v in m['stable']]
    verify(src)
    put('summary',dict(sources=src,checks=checks,groups=groups,stable=stable,tests=tests,
                       text_passed=ok,retain=ok and get('sampling')['passed'],cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
