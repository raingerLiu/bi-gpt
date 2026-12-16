"""Compare the planned interventions and summarize gains and recall failures."""
import gzip, json, sys
import numpy as np
from train import HERE, RES, TRAIN, OLD, SEEDS, OUT, cpu, run, load, save, hashes, verify, digest
from score import ARMS

PARTS={'all':[0,1,2],'unseen':[0],'seen':[1],'start':[2]}


def audit(rows):
    rep=json.loads(run(1,sys.executable,'-B',HERE/'tests/replay.py'))
    for k,v in rep['sha256'].items():
        assert digest((OUT if k.endswith('gate') else TRAIN)/k)==v
    errors=[]
    for a in rep['checks']:
        r=rows[SEEDS.index(a['seed'])]
        assert r['group']==a['group']
        _,parts,bands=r['docs'][a['index']]
        assert sum(t[0] for t in parts)==a['bytes']
        assert a['coverage']['gate']==a['bytes']-bands[0][0]
        for k,name in zip(('local','cut32','cut512','gate'),('off','near','mid','read')):
            delta=sum(p[1+ARMS.index(name)] for p in parts)-a['bits'][k]
            errors.append(abs(delta)/a['bytes'])
    assert len(errors)==40 and max(errors)<1e-9
    a09=OLD/'results/docs.json.gz'
    assert digest(a09)==json.loads((OLD/'results/score.json').read_text())['docs']
    past=[]
    for r,old in zip(rows,json.loads(gzip.decompress(a09.read_bytes())),strict=True):
        assert r['seed']==old['seed']
        if r['group']!='dev': continue
        for (flag,parts,_),(hit,bins) in zip(r['docs'],old['docs'],strict=True):
            n=sum(p[0] for p in parts)
            assert flag==hit and n==sum(b[0] for b in bins[5:])
            assert [p[0] for p in parts]==[sum(b[0] for b in bins[5:8]),bins[8][0],bins[9][0]]
            for j,k in [(1,2),(2,8),(3,9)]:
                past.append(abs(sum(t[j] for t in parts)-sum(t[k] for t in bins[5:]))/n)
    assert len(past)==10890 and max(past)<1e-9
    return dict(replay=rep,checks=len(errors),max_bpb=max(errors),past=len(past),past_error=max(past))


def group(rows,extra,name):
    selected=[r for r in rows if r['group']==name]
    parts=np.array([[d[1] for d in r['docs']] for r in selected])
    bands=np.array([[d[2] for d in r['docs']] for r in selected])
    keep=~np.array([[d[0] for d in r['docs']] for r in selected],dtype=bool)
    strong=np.array([extra[r['seed']] for r in selected])
    lengths=parts[:,:,:,0].sum(2)
    assert np.all(lengths==lengths[0]) and np.all(lengths==bands[:,:,:,0].sum(2))
    n,d=lengths.shape
    total=int(lengths[0].sum())
    assert total==load('data')['groups'][name]['size'] and n==6
    b=bands.sum((0,1))
    res=dict(n=n,docs=d,size=total,excluded=(~keep).sum(1).tolist(),parts={},distance=[])
    for j,(count,hit,gain,hitsaved) in enumerate(b):
        res['distance'].append(dict(index=j,fraction=float(count/n/total),correct=float(hit/count),
             gain=float(gain/n/total),credit=float(hitsaved/n/total),penalty=float((hitsaved-gain)/n/total)))
    rng=np.random.default_rng(11100+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    trim=np.arange(d)!=lengths[0].argmax()
    for label,idx in PARTS.items():
        summed=parts[:,:,idx,:].sum(2)
        w=summed[:,:,0]
        weights=w.sum(1)
        losses={k:summed[:,:,j+1] for j,k in enumerate(ARMS)}
        losses['strong']=strong[:,:,idx].sum(2)
        scores={k:float((v.sum(1)/weights).mean()) for k,v in losses.items()}
        bootden=((sw@w)*dw).sum(1)
        assert min(bootden)>0
        comp={}
        for k,v in losses.items():
            if k=='read':continue
            diff=v-losses['read']
            individual=diff.sum(1)/weights
            ci=np.quantile(((sw@diff)*dw).sum(1)/bootden,[.025,.975])
            comp[k]=dict(mean=float(individual.mean()),ci=ci.tolist(),by_seed=individual.tolist(),
                    wins=int(sum(individual>0)),macro=float((diff[w>0]/w[w>0]).mean()),
                    clean=float(((diff*keep).sum(1)/(w*keep).sum(1)).mean()),
                    trim=float((diff[:,trim].sum(1)/w[:,trim].sum(1)).mean()))
        res['parts'][label]=dict(fraction=float(w.sum()/n/total),models=scores,comparisons=comp)
    assert abs(sum(x['gain'] for x in res['distance'])-res['parts']['all']['comparisons']['off']['mean'])<1e-9
    return res


def main():
    start=cpu()
    for k in ['fit','score','bench','recall','controls','strong']:
        verify(load(k)['sources'])
    for key,filename in [('score','docs.json.gz'),('strong','strong.json.gz'),('recall','pairs.jsonl')]:
        assert digest(RES/filename)==load(key)['sha']
    rows=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    extra={a['seed']:a['bits'] for a in json.loads(gzip.decompress((RES/'strong.json.gz').read_bytes()))}
    result=dict(audit=audit(rows),groups={g:group(rows,extra,g) for g in ('dev','hold')})
    tests=[]
    for k,minimum in [('full',.08),('near',.08),('fixed',.01),('replace',0)]:
        x,y=(result['groups'][g]['parts']['all']['comparisons'][k] for g in ('hold','dev'))
        passed=(x['mean']>=minimum and x['wins']>=5 and x['ci'][0]>0 and
                min(v[f] for v in (x,y) for f in ['mean','macro','clean','trim'])>0)
        tests.append(dict(control=k,threshold=minimum,passed=passed))
        print(k,x,passed)
    bench=load('bench')
    assert digest(RES/'qa.jsonl')==bench['qa']
    candidate=bench['models']['read']
    assert candidate['train']['wide']['size']==512*1024
    cost=candidate['train']['gate']
    deployed=512*1024+15360+cost['state']+cost['reader']
    result.update(tests=tests,text_passed=all(t['passed'] for t in tests),bytes=deployed,
          sampling_passed=candidate['diversity']['ok'] and candidate['us']<=4.24 and deployed<=644*1024)
    qa=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    result['qa']={}
    for bank in ('base','gen'):
        subset=[a for a in qa if a['bank']==bank]
        result['qa'][bank]=dict(n=len(subset),overlap=sum(a['overlap16'] for a in subset),
                                  rare=sum(a['frequency']<20 for a in subset))
    result['sources']=hashes([HERE/'analyze.py',HERE/'tests/replay.py',OLD/'results/score.json',
                              RES/'controls.json',RES/'strong.json'])
    result['cpu_ns']=cpu()-start
    save('summary',result)


if __name__=='__main__':
    main()
