"""Independent replay, paired statistics and address/output attribution."""
import gzip, json, sys
import numpy as np
from train import HERE, RES, OLD, A11, MEM, SEEDS, OUT, TRAIN, cpu, run, load, save, hashes, verify, digest
from score import ARMS


def compressed(name,key):
    p=RES/f'{name}.json.gz'
    assert digest(p)==load(key)['sha']
    return json.loads(gzip.decompress(p.read_bytes()))


def audit(rows,cases):
    rep=json.loads(run(1,sys.executable,'-B',HERE/'tests/replay.py'))
    for k,v in rep['sha256'].items():
        path=OUT if k.endswith('.model') else MEM if k.endswith('.gate') else TRAIN
        assert digest(path/k)==v
    errors=[]
    for a in rep['checks']:
        r=rows[SEEDS.index(a['seed'])]
        assert r['group']==a['group']
        _,parts,bands=r['docs'][a['index']]
        assert sum(t[0] for t in parts)==a['bytes']
        assert a['proposed']==a['bytes']-bands[0][0] and a['hit']==sum(b[3] for b in bands)
        for k in ('base','bridge'):
            errors.append(abs(sum(p[1+ARMS.index(k)] for p in parts)-a[k])/a['bytes'])
    assert len(errors)==16 and max(errors)<1e-10
    ref=json.loads(run(1,sys.executable,'-B',HERE/'tests/align.py'))
    assert ref['model_sha256']==load('fit')['trials'][SEEDS.index(900)]['sha']
    assert ref['cases_sha256']==load('recall')['audit']['sha256'] and len(ref['checks'])==384
    for c in ref['checks']:
        a=cases[c['id']]['results']['paraphrase'][0]
        assert c['query_gap']==a['gap'] and c['fork_distance']==a['distance']
        assert c['offset']==a['offset'] and c['match_length']==a['length'] and c['right']==a['right']
        assert c['span']==a['output']['span'] and a['aligned']==(c['position_error']==0)
    prior=A11/'results/docs.json.gz'
    assert digest(prior)==json.loads((A11/'results/score.json').read_text())['sha']
    past=[]
    for r,t in zip(rows,json.loads(gzip.decompress(prior.read_bytes())),strict=True):
        assert r['seed']==t['seed']
        if r['group']!='dev': continue
        for (flag,p,_),(hit,q,_) in zip(r['docs'],t['docs'],strict=True):
            assert flag==hit
            for i,j in zip(p,q,strict=True):
                assert i[0]==j[0]
                for x,y in ((i[1],j[3]),(i[2],j[8])):
                    past.append(abs(x-y)/max(1,i[0]))
    assert len(past)==21780 and max(past)<1e-10
    return dict(checks=len(errors),max_bpb=max(errors),past=len(past),past_error=max(past),
                positions=len(ref['checks']),replay=rep)


def group(rows,extra,name):
    selected=[r for r in rows if r['group']==name]
    parts=np.array([[d[1] for d in r['docs']] for r in selected])
    bands=np.array([[d[2] for d in r['docs']] for r in selected])
    keep=~np.array([[d[0] for d in r['docs']] for r in selected],dtype=bool)
    noscores=np.array([extra[r['seed']] for r in selected])
    lengths=parts[:,:,:,0].sum(2)
    assert np.all(lengths==lengths[0]) and np.all(lengths==bands[:,:,:,0].sum(2))
    n,d=lengths.shape
    total=int(lengths[0].sum())
    assert total==load('data')['groups'][name]['size'] and n==6
    res=dict(n=n,docs=d,size=total,excluded=(~keep).sum(1).tolist(),parts={},bands=[])
    for count,changed,same,hit,gain in bands.sum((0,1)):
        res['bands'].append(dict(fraction=float(count/n/total),changed=float(changed/count),
                     same=float(same/count),hit=float(hit/count),gain=float(gain/n/total)))
    rng=np.random.default_rng(12000+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    trim=np.arange(d)!=lengths[0].argmax()
    for label,idx in [('all',[0,1,2]),('unseen',[0]),('seen',[1]),('start',[2])]:
        summed=parts[:,:,idx,:].sum(2)
        w=summed[:,:,0]
        weights=w.sum(1)
        losses={k:summed[:,:,j+1] for j,k in enumerate(ARMS)}
        losses['noscores']=noscores[:,:,idx].sum(2)
        scores={k:float((v.sum(1)/weights).mean()) for k,v in losses.items()}
        bootden=((sw@w)*dw).sum(1)
        assert min(bootden)>0
        comp={}
        for k,v in losses.items():
            if k=='bridge':continue
            diff=v-losses['bridge']
            individual=diff.sum(1)/weights
            ci=np.quantile(((sw@diff)*dw).sum(1)/bootden,[.025,.975])
            comp[k]=dict(mean=float(individual.mean()),ci=ci.tolist(),by_seed=individual.tolist(),
                    wins=int(sum(individual>0)),macro=float((diff[w>0]/w[w>0]).mean()),
                    clean=float(((diff*keep).sum(1)/(w*keep).sum(1)).mean()),
                    trim=float((diff[:,trim].sum(1)/w[:,trim].sum(1)).mean()))
        res['parts'][label]=dict(fraction=float(w.sum()/n/total),models=scores,comparisons=comp)
    assert abs(sum(x['gain'] for x in res['bands'])-res['parts']['all']['comparisons']['base']['mean'])<1e-9
    return res


def main():
    start=cpu()
    for k in ['fit','score','recall','diagnostic','ablation','bench','zero']:
        verify(load(k)['sources'])
    rows=compressed('docs','score')
    cases=compressed('cases','recall')
    extra={r['seed']:r['docs'] for r in compressed('ablation','ablation')}
    result=dict(audit=audit(rows,cases),groups={g:group(rows,extra,g) for g in ('dev','hold')})
    tests=[]
    for k,minimum in [('base',.01),('random',0),('replace',0)]:
        x,y=(result['groups'][g]['parts']['all']['comparisons'][k] for g in ('hold','dev'))
        passed=(x['mean']>=minimum and x['wins']>=5 and x['ci'][0]>0 and
                min(v[f] for v in (x,y) for f in ['mean','clean'])>0)
        tests.append(dict(control=k,threshold=minimum,passed=passed))
        print(k,x['mean'],x['ci'],x['wins'],passed)
    r=load('recall')['counts']
    direct=r['query']['all']
    rewrite=r['paraphrase']['all']
    bench=load('bench')
    assert digest(RES/'qa.jsonl')==bench['qa']
    m=bench['models']['bridge']
    result.update(tests=tests,text_passed=all(t['passed'] for t in tests),
                  recall_passed=rewrite['bridge']['both']>=192 and
                  direct['base']['both']-direct['bridge']['both']<=.05*384,
                  sampling_passed=m['diversity']['ok'] and m['us']<=4.24)
    tr=load('diagnostic')['trials']
    result['sensitivity']={}
    for k in tr[0]['tests']:
        per=[r['tests'][k]['aligned']['correct'] for r in tr]
        result['sensitivity'][k]=dict(per_seed=per,mean=sum(per)/(768*len(per)),
                                      both=sum(r['tests'][k]['bridge']['both'] for r in tr))
    result['sources']=hashes([HERE/'analyze.py',HERE/'tests/replay.py',HERE/'tests/align.py',
                              A11/'tests/replay.py',A11/'results/score.json',RES/'zero.json',
                              RES/'ablation.json',RES/'diagnostic.json'])
    result['cpu_ns']=cpu()-start
    save('summary',result)


if __name__=='__main__':
    main()
