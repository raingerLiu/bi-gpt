"""Summarize losses, paired seed/document uncertainty, opportunity costs and QA."""
import gzip, json, sys
import numpy as np
from train import HERE, OUT, RES, OLD, SEEDS, DEV, cpu, build, run, hashes, verify, digest, load, save
from score import ARMS, BINS

WEIGHTS=np.array([0,1,2,4,8,16,32,48,56,64])/64
PARTS={'all':range(5),'risk':[1],'unseen':[0,1,2],'seen':[3],'other':[0,2],
       'rebin_risk':[6],'rebin_unseen':[5,6,7],'rebin_seen':[8],'start':[4]}


def raw_records():
    meta=load('score')
    src=RES/'docs.json.gz'
    assert digest(src)==meta['docs'] and tuple(meta['arms'])==ARMS and tuple(meta['bins'])==BINS
    rows=json.loads(gzip.decompress(src.read_bytes()))
    assert tuple(t['seed'] for t in rows)==SEEDS
    return rows


def audit(rows):
    build('refit',HERE/'tests/refit.cpp')
    refit=json.loads(run(1,'./refit',OUT))
    assert refit['positions']==4096 and not refit['mismatches']
    replay=json.loads(run(1,sys.executable,'-B',HERE/'tests/replay.py'))
    for name,expected in replay['sha256'].items():
        assert digest(OUT/name)==expected
    gaps=[]
    for a in replay['checks']:
        r=rows[SEEDS.index(a['seed'])]
        assert r['group']==a['group']
        doc=r['docs'][a['index']][1][:5]
        assert a['bytes']==sum(b[0] for b in doc)
        for k,loss in a['bits'].items():
            pos=ARMS.index({'near':'short','equal':'half'}.get(k,k))+1
            gaps.append(abs(sum(b[pos] for b in doc)-loss)/a['bytes'])
    assert len(gaps)==32 and max(gaps)<1e-10
    # Compare every dev document with the archived A08 baseline on both common trees.
    prev=OLD/'results/docs.json.gz'
    assert digest(prev)==json.loads((OLD/'results/score.json').read_text())['docs']
    old={t['seed']:t for t in json.loads(gzip.decompress(prev.read_bytes())) if t['group']=='dev'}
    baseline=[]
    for r in rows:
        if r['seed'] not in DEV: continue
        p=old[r['seed']]
        for i,(_,bins) in enumerate(r['docs']):
            n=sum(b[0] for b in bins[:5])
            assert n==sum(p['counts'][i])
            for j,key in enumerate(('near.128','wide.512'),1):
                baseline.append(abs(sum(b[j] for b in bins[:5])-sum(p['loss'][key][i]))/n)
    assert len(baseline)==7260 and max(baseline)<1e-9
    return dict(refit=refit,replay=replay,checks=len(gaps),max_gap=max(gaps),
                baseline=len(baseline),baseline_error=max(baseline))


def summarize(rows,group):
    selected=[r for r in rows if r['group']==group]
    trials=np.array([[doc[1] for doc in t['docs']] for t in selected])
    clean=~np.array([[doc[0] for doc in t['docs']] for t in selected],dtype=bool)
    n,d=trials.shape[:2]
    assert n==6 and d==(605 if group=='dev' else 768)
    lens=trials[:,:,:5,0].sum(2)
    assert (lens==lens[0]).all() and (trials[:,:,:,10:].sum(3)==8*trials[:,:,:,0]).all()
    assert np.max(abs(trials[:,:,:5,:10].sum(2)-trials[:,:,5:,:10].sum(2)))<1e-5
    rng=np.random.default_rng(9000+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    out=dict(n=n,docs=d,size=int(lens[0].sum()),excluded=(~clean).sum(1).tolist(),parts={})
    for key,indices in PARTS.items():
        raw=trials[:,:,indices,:].sum(2)
        w=raw[:,:,0]
        total=w.sum(1)
        scores={k:raw[:,:,i+1] for i,k in enumerate(ARMS)}
        counts=raw[:,:,10:].sum((0,1))
        models={k:float(np.mean(x.sum(1)/total)) for k,x in scores.items()}
        part=dict(models=models,fraction=float(w.sum()/lens.sum()),
                  weights=(counts/counts.sum()).tolist(),near_share=float(counts@WEIGHTS/counts.sum()),
                  comparisons={})
        pairs=[('full','gate'),('wide','gate'),('fixed','gate'),('half','gate'),('second','gate')]
        if key=='all':
            pairs+=[('wide','single'),('single','full'),('single','gate'),('wide','fixed'),
                    ('fixed','first'),('first','second')]
        denominator=((sw@w)*dw).sum(1)
        assert np.all(denominator>0)
        for a,b in pairs:
            delta=scores[a]-scores[b]
            by_seed=delta.sum(1)/total
            boot=((sw@delta)*dw).sum(1)/denominator
            select=np.arange(d)!=lens[0].argmax()
            part['comparisons'][a+'-'+b]=dict(
                gain=float(by_seed.mean()),wins=int(sum(by_seed>0)),by_seed=by_seed.tolist(),
                ci=np.quantile(boot,[.025,.975]).tolist(),macro=float((delta[w>0]/w[w>0]).mean()),
                trim=float((delta[:,select].sum(1)/w[:,select].sum(1)).mean()),
                clean=float(((delta*clean).sum(1)/(w*clean).sum(1)).mean()),
                contribution=float(delta.sum()/lens.sum()))
        out['parts'][key]=part
    return out


def main():
    start=cpu()
    inputs=['fit','gates','score','bench']
    for k in inputs:
        verify(load(k)['sources'])
    rows=raw_records()
    result=dict(audit=audit(rows),groups={g:summarize(rows,g) for g in ['dev','hold']})
    tests=[]
    for part,name,minimum,wins in [('all','fixed-gate',.005,5),('risk','wide-gate',.05,0),
                                  ('all','full-gate',0,0),('risk','full-gate',0,0)]:
        hold,dev=(result['groups'][k]['parts'][part]['comparisons'][name] for k in ['hold','dev'])
        passed=(hold['gain']>=minimum and hold['wins']>=wins and hold['ci'][0]>0 and hold['clean']>0
                and dev['gain']>0 and dev['clean']>0)
        tests.append(dict(part=part,comparison=name,minimum=minimum,wins=wins,passed=passed))
        print(part,name,hold['gain'],hold['ci'],hold['wins'],passed)
    result.update(tests=tests,passed=all(t['passed'] for t in tests))
    bench=load('bench')
    qa=RES/'qa.jsonl'
    assert digest(qa)==bench['qa']
    questions=[json.loads(r) for r in qa.read_text().splitlines()]
    result['qa']={}
    for bank in ('base','gen'):
        qs=[q for q in questions if q['bank']==bank]
        sub=dict(n=len(qs),overlap=sum(q['overlap16'] for q in qs),rare=sum(q['frequency']<20 for q in qs))
        for key in ('gate','full'):
            answers=[q['answers'][key] for q in qs]
            sub[key]=dict(hits=sum(r['hit'] for r in answers),unique=len({r['answer'] for r in answers}),
                          first=answers[0]['answer'])
        result['qa'][bank]=sub
    result['sources']=hashes([HERE/'analyze.py',HERE/'tests/replay.py',HERE/'tests/refit.cpp',
                              RES/'score.json',RES/'bench.json',OLD/'results/score.json'])
    result['cpu_ns']=cpu()-start
    save('summary',result)


if __name__=='__main__':
    main()
