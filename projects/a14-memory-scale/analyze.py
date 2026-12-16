"""Crossed fits, paired document uncertainty and stable history strata."""
import gzip,json,sys
import numpy as np
from train import HERE,RES,A11,SEEDS,LEVELS,load,save,verify,digest,hashes,run,cpu
from score import SPECS,ARMS

PRIMARY='64.8192'
REFERENCE='8.512'
# History classes: never, first observed at 9, 33 or 65 MiB, and document start.
# A match is the presence of an A11 proposal before inspecting the target.
FIXED={'all':list(range(10)),'start':[8,9],'match':[1,3,5,7,9],'no_match':[0,2,4,6,8],
       'old_seen':[2,3],'old_unseen':[0,1,4,5,6,7],
       'old_seen_match':[3],'old_seen_no_match':[2],
       'old_unseen_match':[1,5,7],'old_unseen_no_match':[0,4,6],
       'newly_seen':[4,5,6,7],'still_unseen':[0,1]}


def unpack():
    meta=load('score')
    path=RES/'docs.json.gz'
    assert digest(path)==meta['sha']
    records=json.loads(gzip.decompress(path.read_bytes()))
    for t in records:
        for arms in t['scores'].values():
            assert list(arms)==ARMS
            for on,off in zip(arms['on'],arms['off'],strict=True):
                off[:]=[v for pair in zip(on[::2],off,strict=True) for v in pair]
    return records


def audit(records,models):
    checks=json.loads(run(5,sys.executable,'-B',HERE/'tests/replay.py'))
    assert not checks['selftest']
    gaps=[]
    for name,v in checks['sha256'].items():
        s,m,c,arm=name.split('.')
        assert models[int(s),int(m)][c][arm]['sha']==v
    for test in checks['checks']:
        r=next(t for t in records if t['seed']==test['seed'] and t['group']==test['group'])
        j=test['index']
        n=sum(r['counts'][j])
        assert n==test['bytes'] and sum(r['counts'][j][1::2])==test['matches']
        assert sum(r['hits'][j])==test['hits']
        key=test['model'].split('.',1)[1]
        for arm in ARMS:
            gaps.append(abs(sum(r['scores'][key][arm][j])-test[arm])/n)
    assert len(gaps)==72 and max(gaps)<1e-9
    return dict(samples=checks['checks'],readings=len(gaps),max_error=max(gaps))


def summary(group,records):
    subset=[t for t in records if t['group']==group]
    assert tuple(t['seed'] for t in subset)==SEEDS
    lens=np.array([t['counts'] for t in subset])
    hits=np.array([t['hits'] for t in subset])
    sizes=lens.sum(2)
    assert np.all(sizes==sizes[0]) and np.all(hits<=lens) and not hits[:,:,::2].any()
    assert np.all(lens[:,:,1::2].sum(2)==lens[0,:,1::2].sum(1))
    n,d=sizes.shape
    total=int(sizes[0].sum())
    assert total==load('data')['groups'][group]['size']
    keep=np.ones((n,d),bool)
    for j,t in enumerate(subset):keep[j,t['overlap']]=False
    rng=np.random.default_rng(14400+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    trim=np.arange(d)!=sizes[0].argmax()
    norms={}
    def paired(diff,idx):
        a=diff[:,:,idx].sum(2)
        w=lens[:,:,idx].sum(2)
        den=w.sum(1)
        if tuple(idx) not in norms:norms[tuple(idx)]=((sw@w)*dw).sum(1)
        boot=((sw@a)*dw).sum(1)/norms[tuple(idx)]
        x=a.sum(1)/den
        return dict(mean=float(x.mean()),wins=int((x>0).sum()),by_seed=x.tolist(),
                    macro=float((a[w>0]/w[w>0]).mean()),
                    trim=float((a[:,trim].sum(1)/w[:,trim].sum(1)).mean()),
                    clean=float(((a*keep).sum(1)/(w*keep).sum(1)).mean()),
                    ci=np.quantile(boot,[.025,.975]).tolist())

    out=dict(docs=d,size=total,excluded=(~keep).sum(1).tolist(),models={},tests={})
    cache={}
    for mb,cap in SPECS:
        key=f'{mb}.{cap}'
        loss={arm:np.array([t['scores'][key][arm] for t in subset]) for arm in ARMS}
        cache[key]=loss
        assert np.all(loss['off'][:,:,::2]==loss['on'][:,:,::2])
        last={8:1,32:2,64:3}[mb]
        current=list(range(2,2*last+2))
        unseen=[0,1]+list(range(2*last+2,8))
        parts={}
        for label,idx in dict(FIXED,seen=current,unseen=unseen,seen_match=current[1::2],
                              seen_no_match=current[::2],unseen_match=unseen[1::2],
                              unseen_no_match=unseen[::2]).items():
            counts=lens[:,:,idx].sum((1,2))
            assert np.all(counts>0)
            bits={k:a[:,:,idx].sum((1,2)) for k,a in loss.items()}
            scores={k:float((a/counts).mean()) for k,a in bits.items()}
            parts[label]=dict(**scores,fraction=float(counts.sum()/n/total),
                  memory=float(((bits['off']-bits['on'])/counts).mean()),
                  residual=float(bits['on'].sum()/n/total),
                  hit_rate=float(hits[:,:,idx].sum()/counts.sum()))
        out['models'][key]=dict(parts=parts,
              on_by_seed=(loss['on'].sum((1,2))/total).tolist(),
              off_on=paired(loss['off']-loss['on'],FIXED['all']),
              single_on=paired(loss['single']-loss['on'],FIXED['all']))
    # These are genuinely crossed comparisons. The calibration corpus is
    # identical; the learned table is refit for each tree.
    pairs={'overall':(REFERENCE,PRIMARY),'data8_32_small':('8.512','32.512'),
           'data32_64_small':('32.512','64.512'),'data8_32_mid':('8.1536','32.1536'),
           'data32_64_mid':('32.1536','64.1536'),'data32_64_large':('32.4096','64.4096'),
           'capacity8':('8.512','8.1536'),'capacity32':('32.512','32.4096'),
           'capacity64':('64.512',PRIMARY),'capacity64_last':('64.4096',PRIMARY)}
    for name,(a,b) in pairs.items():
        diff=cache[a]['on']-cache[b]['on']
        out['tests'][name]=dict(before=a,after=b,**paired(diff,FIXED['all']))
    out['tests']['resource']=out['models'][PRIMARY]['single_on']
    diff=cache[REFERENCE]['on']-cache[PRIMARY]['on']
    out['fixed_effect']={k:paired(diff,idx) for k,idx in FIXED.items() if k!='all'}
    return out


def main():
    start=cpu()
    for name in ('fit','score','labels','label-check'):verify(load(name)['sources'])
    records=unpack()
    train=load('fit')
    models={(t['seed'],t['mb']):t['runs'] for t in train['trials']}
    audit_result=audit(records,models)
    out=dict(audit=audit_result,groups={name:summary(name,records) for name in ('dev','hold')})
    out['caps']={}
    for mb,cap in SPECS:
        r=[models[s,mb][str(cap)] for s in SEEDS]
        out['caps'][f'{mb}.{cap}']=dict(
            tree=[t['tree']['size'] for t in r],single=[t['single']['size'] for t in r],
            train_s=float(np.mean([sum(t['tree']['ns']+t['gate']['ns']) for t in r])/1e9),
            single_s=float(np.mean([sum(t['single']['ns']) for t in r])/1e9),
            peak=max(t[k]['peak'] for t in r for k in ('tree','gate','single')))
    decisions=[]
    for name,threshold in [('overall',.08),('resource',.05)]:
        a,b=(out['groups'][g]['tests'][name] for g in ['hold','dev'])
        ok=a['mean']>=threshold and a['wins']==4 and a['ci'][0]>0 and all(
              min(t[k] for k in ('mean','clean','macro','trim'))>0 for t in (a,b))
        decisions.append(dict(test=name,threshold=threshold,passed=ok))
        print(name,a,ok)
    out.update(tests=decisions,quality_gain_passed=all(d['passed'] for d in decisions),
               sources=hashes([HERE/'analyze.py',HERE/'tests/replay.py',A11/'tests/replay.py',
                               RES/'score.json',RES/'label-check.json']))
    out['cpu_ns']=cpu()-start
    save('summary',out)


if __name__=='__main__':
    main()
