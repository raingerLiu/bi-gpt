"""Audit independent replays and compare text quality and in-document recall."""
import gzip,json
import numpy as np
from train import (HERE, RES, SEEDS, OUT, A12, cpu, run, build, digest, load, save, hashes, verify, frozen)
from score import ARMS
from recall import FORMS,summarize


def data(path,sha):
    assert digest(path)==sha
    return json.loads(gzip.decompress(path.read_bytes()))


def audit(records):
    for name in ('replay','undo'):build(name,HERE/f'tests/{name}.cpp')
    undo=json.loads(run(1,'./undo',*frozen(900)))
    assert undo['trials']>3000 and undo['mismatches']==0
    gaps=[]
    for s,name in [(810,'dev'),(900,'hold')]:
        lines=run(1,'./replay',*frozen(s),OUT/f'{name}.eval').splitlines()
        for line,(_,parts,counts,_) in zip(lines,records[SEEDS.index(s)]['docs'],strict=True):
            n,a,b,starts,active,hits=map(float,line.split())
            assert n==sum(x[0] for x in parts)
            assert counts[0][:3]==[starts,active,hits]
            gaps.extend([abs(sum(x[j] for x in parts)-v)/n for j,v in [(1,a),(3,b)]])
    assert max(gaps)<1e-9 and len(gaps)==3258
    earlier=data(A12/'results/docs.json.gz',json.loads((A12/'results/score.json').read_text())['sha'])
    prior=[]
    for a,b in zip(earlier,records,strict=True):
        assert a['seed']==b['seed']
        if a['group']!='dev':continue
        for (x,p,_),(y,q,_,_) in zip(a['docs'],b['docs'],strict=True):
            assert x==y
            for i,j in zip(p,q,strict=True):
                assert i[0]==j[0]
                for v,w in [(i[2],j[1]),(i[6],j[2])]:
                    prior.append(abs(v-w)/max(1,j[0]))
    assert len(prior)==21780 and max(prior)<1e-9
    return dict(undo=undo,checks=len(gaps),max_error=max(gaps),old=len(prior),old_error=max(prior))


def text_group(rows,extra,name):
    chosen=[r for r in rows if r['group']==name]
    p=np.array([[d[1] for d in r['docs']] for r in chosen])
    usage=np.array([[d[2] for d in r['docs']] for r in chosen])
    counts=np.array([[d[3] for d in r['docs']] for r in chosen])
    keep=~np.array([[d[0] for d in r['docs']] for r in chosen],bool)
    lengths=p[:,:,:,0].sum(2)
    assert np.all(lengths==lengths[0])
    n,d=lengths.shape
    total=int(lengths[0].sum())
    assert total==load('data')['groups'][name]['size'] and n==6
    res=dict(n=n,docs=d,size=total,excluded=(~keep).sum(1).tolist(),parts={},usage={})
    for k,(starts,active,hits,budget) in zip(ARMS[2:],usage.sum((0,1)),strict=True):
        res['usage'][k]=dict(starts=float(starts/n/total),fraction=float(active/n/total),
             precision=float(hits/active),planned=float(budget/starts),actual=float(active/starts))
    opportunities,trials,entered,gain,credit=counts.sum((0,1))/n/total
    res['readout']=dict(opportunities=opportunities,trials=trials,entered=entered,credit=credit,debit=credit-gain)
    rng=np.random.default_rng(13355+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    trim=np.arange(d)!=lengths[0].argmax()
    for label,idx in [('all',[0,1,2]),('unseen',[0]),('seen',[1]),('start',[2])]:
        raw=p[:,:,idx,:].sum(2)
        w=raw[:,:,0]
        weights=w.sum(1)
        losses={k:raw[:,:,j+1] for j,k in enumerate(ARMS)}
        if name=='hold':
            losses['relax']=np.array([x['loss'] for x in extra])[:,:,idx].sum(2)
        scores={k:float((v.sum(1)/weights).mean()) for k,v in losses.items()}
        bootden=((sw@w)*dw).sum(1)
        assert min(bootden)>0
        comp={}
        for k,v in losses.items():
            if k=='span': continue
            diff=v-losses['span']
            individual=diff.sum(1)/weights
            ci=np.quantile(((sw@diff)*dw).sum(1)/bootden,[.025,.975])
            comp[k]=dict(mean=float(individual.mean()),ci=ci.tolist(),by_seed=individual.tolist(),
                    wins=int(sum(individual>0)),macro=float((diff[w>0]/w[w>0]).mean()),
                    clean=float(((diff*keep).sum(1)/(w*keep).sum(1)).mean()),
                    trim=float((diff[:,trim].sum(1)/w[:,trim].sum(1)).mean()))
        res['parts'][label]=dict(fraction=float(w.sum()/n/total),models=scores,comparisons=comp)
    assert abs(res['parts']['all']['comparisons']['base']['mean']-gain)<1e-10
    return res


def main():
    start=cpu()
    for key in ['score','recall','bench','zero','trace','diagnostic']:verify(load(key)['sources'])
    rows=data(RES/'docs.json.gz',load('score')['sha'])
    extra=data(RES/'diagnostic.json.gz',load('diagnostic')['sha'])
    report=dict(audit=audit(rows),groups={k:text_group(rows,extra,k) for k in ('dev','hold')})
    x,y=(report['groups'][k]['parts']['all']['comparisons']['base'] for k in ('hold','dev'))
    report['text_passed']=x['mean']>=.01 and x['ci'][0]>0 and x['wins']>=5 and min(x['clean'],y['mean'],y['clean'])>0
    report['cases']=[]
    for t,z in zip(load('recall')['trials'],extra,strict=True):
        assert t['seed']==z['seed']
        items=data(RES/f"{t['seed']}.json.gz",t['sha'])
        result={}
        for a,b in zip(items,z['raw'],strict=True):
            for f in FORMS:
                for v,r in zip(a['results'][f],b[f],strict=True):
                    v['span']['raw']=r
                    v['span']['over']=0
        relaxed=summarize(items)
        for k,q in t['counts'].items():
            score=q['paraphrase']['span']
            original=q['query']
            rate=score['both']/q['paraphrase']['pairs']
            drop=(original['base']['both']-original['span']['both'])/original['pairs']
            wrong=q['absent']['span']['borrowed']/q['absent']['total']
            result[k]=dict(rate=rate,drop=drop,wrong=wrong,passed=rate>=.5 and drop<=.05 and wrong<=.05,
                relaxed={f:{key:relaxed[k][f]['span'][key] for key in ('both','correct','borrowed','changed')} for f in FORMS},
                relaxed_joint=relaxed[k]['paraphrase']['span']['joint'])
        report['cases'].append(dict(seed=t['seed'],**result))
    report['recall_passed']=all(report['cases'][0][k]['passed'] for k in ('single','double'))
    candidate=load('bench')['models']['span']
    report['space']={k:rows[0][k] for k in ['budget','journal','decision']}
    report['sampling_passed']=candidate['diversity']['ok'] and candidate['us']<=4.24 and rows[0]['budget']<=644*1024
    report['sources']=hashes([HERE/'analyze.py',HERE/'tests/replay.cpp',HERE/'tests/undo.cpp',A12/'results/score.json',
                  *[RES/f'{k}.json' for k in ('score','bench','recall','diagnostic','trace','zero')]])
    report['cpu_ns']=cpu()-start
    save('summary',report)
    print(report['audit'],x,report['cases'][0])


if __name__=='__main__':
    main()
