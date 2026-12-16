"""Recompute paired estimates from document rows; no training or test-set access."""
import json,statistics
import numpy as np
from run import HERE, SPLITS, digest

RES=HERE/'results'
N=10000


def load(name):
    return json.loads((RES/(name+'.json')).read_text())


def summarize(split, matrix, decoded, diagnostic, pools):
    seeds=list(SPLITS[split])
    trials=[t for t in matrix['trials'] if t['group']==split]
    ds=[t for t in diagnostic['trials'] if t['group']==split]
    assert [t['seed'] for t in trials]==[t['seed'] for t in ds]==seeds
    n=len(seeds)
    lens=np.asarray([r[0] for r in trials[0]['runs']['bit-256']['docs']])
    assert int(lens.sum())==pools['datasets'][split]['size']
    assert len(lens)==pools['datasets'][split]['docs']
    rng=np.random.default_rng(736+seeds[0])
    sw=rng.multinomial(n,np.ones(n)/n,size=N).astype(float)
    dw=rng.multinomial(len(lens),np.ones(len(lens))/len(lens),size=N).astype(float)
    weighted=n*(dw@lens)
    excluded=[pools['seeds'][str(s)]['overlap_docs'] for s in seeds]
    costs={}
    models={}
    for key in [*sorted(trials[0]['runs']), 'matched']:
        raw=[t['runs'][key] for t in trials] if key!='matched' else [d['matched'] for d in ds]
        fits=[d['runs'][key] for d in ds] if key!='matched' else raw
        losses=np.asarray([r['docs'] for r in raw])
        assert np.all(losses[:,:,0]==lens[None,:])
        costs[key]=losses[:,:,1]
        errors=costs[key].sum(axis=1)/lens.sum()
        assert np.allclose(errors,[r['bpb'] for r in raw],rtol=0,atol=1e-10)
        model=dict(bpb=float(errors.mean()), train_bpb=statistics.mean(r['fit_bpb'] for r in fits),
                   kib=statistics.mean(r['bytes']/1024 for r in raw),
                   peak_mib=statistics.mean(r['vmhwm_kib']/1024 for r in fits),
                   macro=float((costs[key]/lens).mean()))
        models[key]=model
        if key=='matched':
            assert all(0<=t['runs']['bit-256']['bytes']-a['bytes']<6 for t,a in zip(trials,raw))
            continue
        cap=int(key.split('-')[1])
        assert all(16+x['records']*(6 if key.startswith('table') else 8)+32*x['sets']==x['bytes']<=cap*1024 for x in raw)
        for field in ('fit_ns','score_ns','input_ns','export_ns'):
            model[field.replace('_ns','_ms')]=statistics.mean(r[field] for r in raw)/1e6
        model['sets']=statistics.mean(r['sets'] for r in raw)
        for style in ('sample','greedy'):
            records=[decoded[str(seed)][key][style] for seed in seeds]
            medians=[statistics.median(r['wall_ns'])/r['count']/1000 for r in records]
            model[style]=dict(us=statistics.median(medians),max_us=max(medians),
                              unique8=statistics.median(r['unique_8grams'] for r in records),
                              distinct=statistics.median(r['distinct'] for r in records))
    paired={}
    for key in ('set-64','table-64','set-256','table-256','matched'):
        cap='64' if key.endswith('-64') else '256'
        diff=costs['bit-'+cap]-costs[key]
        gaps=diff.sum(axis=1)/lens.sum()
        boot=((sw@diff)*dw).sum(axis=1)/weighted
        clean=[]
        for d,indices in zip(diff,excluded):
            keep=np.ones(len(lens),dtype=bool)
            keep[indices]=False
            clean.append(d[keep].sum()/lens[keep].sum())
        keep=np.arange(len(lens))!=lens.argmax()
        paired[key]=dict(mean=float(gaps.mean()),wins=int((gaps>0).sum()),n=n,
                         ci=np.quantile(boot,[.025,.975]).tolist(),individual=gaps.tolist(),
                         macro=float((diff/lens).mean()),clean=float(np.mean(clean)),
                         drop_long=float(diff[:,keep].sum()/n/lens[keep].sum()))
    return dict(models=models,paired=paired,docs=len(lens),size=int(lens.sum()),n=n,
                overlap=len(set(j for indices in excluded for j in indices)))


def main():
    matrix=load('matrix')
    for name,h in matrix['sources'].items():
        assert digest(HERE/name)==h, name
    mh=digest(RES/'matrix.json')
    decode,diag,audit=map(load,('decode','diagnostic','verification'))
    assert audit['matrix']==decode['matrix']==diag['matrix']==mh
    assert audit['max_gap_bpb']<1e-9 and audit['checkpoints']==192
    assert digest(HERE/'src/diagnostic.cpp')==diag['source']
    assert digest(HERE/'diagnostic.py')==diag['script'] and digest(HERE/'decode.py')==decode['script']
    data={k:summarize(k,matrix,decode['data'],diag,load('pools')) for k in SPLITS}
    for group,v in data.items():
        print(group,v['docs'],v['size'])
        for name,m in v['models'].items():
            print(name, *[round(m[k],5) for k in ['train_bpb','bpb','kib','peak_mib']],
                  round(m.get('fit_ms',0),2),round(m.get('sample',{}).get('us',0),4))
        for key,c in v['paired'].items():
            print(key,*(round(c[k],5) for k in ('mean','macro','clean','drop_long')),c['wins'],
                  [round(v,5) for v in c['ci']])
    data['matrix']=mh
    data['bootstrap_repeats']=N
    (RES/'summary.json').write_text(json.dumps(data,indent=1)+'\n')


if __name__=='__main__':
    main()
