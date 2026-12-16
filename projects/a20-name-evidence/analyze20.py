"""Agreement with source spellings. All denominators count abstentions."""
from predict import *
import numpy as np
from statistics import mean

ARMS=['freq','rule','blind','rank','select','swap']
J=ARMS.index('rank')


def trial(s,fit,preds,records,reference):
    result={}
    details=[]
    for v,e in zip(preds,records,strict=True):
        k,gold=e[:2]
        if v is None:
            assert k in reference
            details.append(None)
            continue
        assert k not in reference
        options,wrong,chosen=v
        assert len(options)==len(wrong)
        assert pick(options,fit)==chosen[:5]
        shuffled=[[*row[:4],h] for row,h in zip(options,wrong)]
        assert pick(shuffled,fit)[3]==chosen[5]
        prom=next((x for x in options if x[0]==gold),None)
        assert len({x[0] for x in options})==len(options)
        kept=[i>=0 for i in chosen]
        hits=[i!=-1 and options[i][0]==gold for i in chosen]
        details.append(hits)
        groups=['missing']
        if not options:groups.append('empty')
        if prom:
            groups+=['covered','alone' if not prom[3] else 'mentioned']
            if len(options)>1:groups.append('competing')
        else:groups.append('absent')
        if e[7]>=64 and not e[9+s-900]:groups.append('clean')
        for tag in groups:
            out=result.setdefault(tag,Counter())
            out['n']+=1
            for arm,h,accept in zip(ARMS,hits,kept):
                out[arm]+=h
                out[arm+'_answered']+=accept
    total=sum(reference.get(e[0])==e[1] for e in records)
    return dict(seed=s,groups=result,explicit=total),details


def analyze():
    data,fit,raw=map(get20,['data','fit','score'])
    for m in (data,fit,raw):verify(m['sources'])
    records=data['records']
    train=unstore('train',load('train')['sha'])
    trials=[]
    rows=[]
    for s,t,r in zip(SEEDS,fit['trials'],raw['trials'],strict=True):
        assert t['seed']==s==r['seed']
        p=RESULT/f'{s}.outputs.gz'
        assert digest(p)==r['sha']
        ref={k:v for k,v,*_ in train[str(s)]['values']}
        out,flags=trial(s,t,json.loads(gzip.decompress(p.read_bytes())),records,ref)
        trials.append(out)
        rows.append(flags)
    combined={}
    for k in trials[0]['groups']:
        combined[k]={f:sum(t['groups'][k][f] for t in trials) for f in trials[0]['groups'][k]}
    # One resampling weight per source document, including all keys in it.
    ids={doc:i for i,doc in enumerate(sorted(set(e[3] for e in records)))}
    w=np.zeros((4,len(ids)),float)
    scores=np.zeros((*w.shape,len(ARMS)))
    for j,row in enumerate(rows):
        for values,e in zip(row,records):
            if values is not None:
                idx=ids[e[3]]
                w[j,idx]+=1
                scores[j,idx]+=values
    rng=np.random.default_rng(201901)
    sw=rng.multinomial(4,[.25]*4,size=10000).astype(float)
    dw=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=10000).astype(float)
    den=dw@w.T
    assert (den>0).all()
    tests={}
    for k in ['freq','rule','blind','swap']:
        gain=scores[:,:,J]-scores[:,:,ARMS.index(k)]
        d=gain.sum(1)/w.sum(1)
        boot=(((dw@gain.T)/den)*sw).sum(1)/4
        clean=mean((a['groups']['clean']['rank']-a['groups']['clean'][k])/a['groups']['clean']['n'] for a in trials)
        tests[k]=dict(delta=float(d.mean()),wins=int((d>0).sum()),by_pool=d.tolist(),
                      ci=np.quantile(boot,[.025,.975]).tolist(),clean=clean)
    criterion={k:d['wins']==4 and (k not in ('rule','freq') or
                      (d['delta']>=.01 and d['ci'][0]>0 and d['clean']>0)) for k,d in tests.items()}
    net=[2*t['groups']['missing']['select']-t['groups']['missing']['select_answered'] for t in trials]
    criterion['select']=min(net)>0
    return dict(trials=trials,all=combined,docs=len(ids),tests=tests,utility=net,passed=criterion)


if __name__=='__main__':
    start=cpu()
    src=sources20(P/'analyze20.py',P/'predict.py',RESULT/'data.json',RESULT/'fit.json',RESULT/'score.json')
    d=analyze()
    print(d['tests'],d['utility'],d['passed'],d['all']['missing'])
    dump('summary',dict(sources=src,**d,cpu_ns=cpu()-start))
