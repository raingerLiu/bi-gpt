"""Paired uncertainty, raw document cross-checks and test usage."""
import gzip, json, sys
import numpy as np
from prepare import DEV
from train import (HERE, RES, TRAIN, OLD, SEEDS, ARMS, CAPS, cpu, load, save,
                   run, hashes, verify, digest)

SLICES={'all':range(5),'unseen':[0,1,2],'seen':[3],'risk':[1],'low':[0],'mid':[2],'start':[4]}


def rows():
    p,q=RES/'docs.json.gz',RES/'extra.json.gz'
    assert digest(p)==load('score')['docs'] and digest(q)==load('diagnostic')['sha']
    out=json.loads(gzip.decompress(p.read_bytes()))
    for r,t in zip(out,json.loads(gzip.decompress(q.read_bytes())),strict=True):
        assert r['seed']==t['seed']
        r['loss'].update(t['loss'])
    return out


def audit(records,fit):
    replay=json.loads(run(1,sys.executable,'-B',HERE/'tests/replay.py'))
    errs=[]
    for a in replay['checks']:
        j=SEEDS.index(a['seed'])
        r=records[j]
        key=a['model'].split('.',1)[1]
        assert r['group']==a['group']
        assert replay['models'][a['model']]['sha256']==fit[j]['runs'][key]['sha']
        assert r['counts'][a['index']]==a['bytes']
        for n,x,y in zip(a['bytes'],a['bits'],r['loss'][key][a['index']],strict=True):
            errs.append(abs(x-y)/max(1,n))
    assert len(errs)==120 and max(errs)<1e-10
    prior=OLD/'results/docs.json.gz'
    assert digest(prior)==json.loads((OLD/'results/score.json').read_text())['docs']
    checks=[]
    for r,t in zip(records,json.loads(gzip.decompress(prior.read_bytes())),strict=True):
        assert r['seed']==t['seed']
        if r['seed'] not in DEV: continue
        for counts,bits,hit,(flag,bins) in zip(r['counts'],r['loss']['raw.644'],r['overlap'],t['docs'],strict=True):
            assert flag==hit
            for n,x,b in zip(counts,bits,bins[5:],strict=True):
                assert b[0]==n
                checks.append(abs(x-b[9])/max(1,n))
    assert len(checks)==6*605*5 and max(checks)<1e-9
    return dict(models=replay['models'],readings=len(errs),error=max(errs),
                baseline_readings=len(checks),baseline_error=max(checks))


def summarize(records,group):
    chosen=[r for r in records if r['group']==group]
    lens=np.array([r['counts'] for r in chosen])
    sizes=lens.sum(2)
    assert np.all(sizes==sizes[0])
    keep=~np.array([r['overlap'] for r in chosen],bool)
    n,d=sizes.shape
    total=int(sizes[0].sum())
    assert n==6 and total==load('data')['groups'][group]['size']
    losses={k:np.array([r['loss'][k] for r in chosen]) for k in chosen[0]['loss']}
    res=dict(seeds=[r['seed'] for r in chosen],docs=d,size=total,overlap=(~keep).sum(1).tolist(),parts={})
    rng=np.random.default_rng(10503+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    trim=np.arange(d)!=sizes[0].argmax()
    for label,idx in SLICES.items():
        w=lens[:,:,idx].sum(2)
        den=w.sum(1)
        bootden=((sw@w)*dw).sum(1)
        assert min(bootden)>0
        costs={k:v[:,:,idx].sum(2) for k,v in losses.items()}
        part=dict(fraction=float(w.sum()/n/total),models={k:float(np.mean(v.sum(1)/den)) for k,v in costs.items()},
                  gains={})
        comparisons=['raw.644','shuffle.644','random.644','root.644']
        if label in ('all','unseen'):
            comparisons+=['raw.128','shuffle.128','raw.1536','shuffle.1536']
        for key in comparisons:
            base='shared.'+key.split('.')[1]
            diff=costs[key]-costs[base]
            individual=diff.sum(1)/den
            ci=np.quantile(((sw@diff)*dw).sum(1)/bootden,[.025,.975])
            part['gains'][key]=dict(mean=float(individual.mean()),ci=ci.tolist(),wins=int(sum(individual>0)),
                by_seed=individual.tolist(),contribution=float(diff.sum()/n/total),
                macro=float((diff[w>0]/w[w>0]).mean()),
                clean=float(((diff*keep).sum(1)/(w*keep).sum(1)).mean()),
                trim=float((diff[:,trim].sum(1)/w[:,trim].sum(1)).mean()))
        res['parts'][label]=part
    usage={}
    for arm in ARMS:
        st=[r['stats'][arm+'.644'] for r in chosen]
        reads,ops,depth=(np.sum([v[k] for v in st],axis=0) for k in ('reads','ops','depth'))
        coded=reads[64:120].reshape(7,8)
        usage[arm]=dict(coded_reads=float(coded.sum()/reads.sum()),tests_per_bit=float(reads.sum()/n/total/8),
                        coded_nodes=float(ops[64:].sum()/ops.sum()),by_position=coded.sum(1).tolist(),
                        by_code=coded.sum(0).tolist(),depth=depth.tolist())
    res['usage']=usage
    return res


def main():
    start=cpu()
    for k in ['fit','score','diagnostic','bench']: verify(load(k)['sources'])
    records=rows()
    fit=load('fit')['trials']
    result=dict(audit=audit(records,fit),groups={g:summarize(records,g) for g in ('dev','hold')})
    tests=[]
    for subset,minimum in [('all',.02),('unseen',.01)]:
        for arm in ['raw','shuffle']:
            hold,dev=(result['groups'][g]['parts'][subset]['gains'][arm+'.644'] for g in ['hold','dev'])
            ok=hold['mean']>=minimum and hold['wins']>=5 and hold['ci'][0]>0 and min(
                hold['clean'],dev['mean'],dev['clean'])>0
            tests.append(dict(arm=arm,subset=subset,minimum=minimum,passed=ok))
            print(subset,arm,hold['mean'],hold['ci'],hold['wins'],ok)
    result.update(tests=tests,passed=all(t['passed'] for t in tests))
    moved=[]
    for t in fit:
        path=TRAIN/f"{t['seed']}.all"
        assert digest(path)==load('data')['pools'][str(t['seed'])]
        counts=np.bincount(np.fromfile(path,dtype=np.uint8),minlength=256)
        counts[0]=0
        a,b=(np.frombuffer(bytes.fromhex(t['books'][k]),dtype=np.uint8) for k in ('shared','shuffle'))
        moved.append(dict(seed=t['seed'],fraction=float(counts[a!=b].sum()/counts.sum()),
                          changed=int((a!=b).sum()),distinct=int(len(np.unique(a[counts>0])))))
    result['moved']=moved
    bench=load('bench')
    assert digest(RES/'qa.jsonl')==bench['qa']
    qa=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    result['qa']={}
    for bank in ('base','gen'):
        selected=[q for q in qa if q['bank']==bank]
        r=dict(n=len(selected),overlap=sum(q['overlap16'] for q in selected),rare=sum(q['frequency']<20 for q in selected))
        for k in ARMS:
            a=[q['answers'][k] for q in selected]
            r[k]=dict(hits=sum(x['hit'] for x in a),unique=len({x['answer'] for x in a}),example=a[0]['answer'])
        result['qa'][bank]=r
    result['sources']=hashes([HERE/'analyze.py',HERE/'tests/replay.py',RES/'diagnostic.json',
                              RES/'bench.json',OLD/'results/score.json'])
    result['cpu_ns']=cpu()-start
    save('summary',result)


if __name__=='__main__':
    main()
