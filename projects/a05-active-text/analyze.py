"""Frozen predictions only. Paired cluster bootstrap across both training pools and documents."""
from pathlib import Path
import json
import hashlib
import statistics as st
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE/'results'
BOOT = 10000


def read(name):
    return json.loads((RES/f'{name}.json').read_text())


def verify(data):
    for name,h in data['sources'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h, name


def analysis(phase):
    exp=read(phase)
    verify(exp)
    rows=exp['trials']
    meta=read('pools')
    diagnostic=read('diagnostic')
    verify(diagnostic)
    control={x['seed']:x for x in diagnostic['trials']}
    main=phase=='initial'
    assert [x['seed'] for x in rows]==list(range(600,616) if main else range(700,708))
    lens=np.array([d[0] for d in rows[0]['runs']['bytes-random']['docs']])
    assert len(lens)==meta['dev'][exp['split']]['n']
    assert lens.sum()==meta['dev'][exp['split']]['size']
    losses={}
    by_arm={}
    for name in rows[0]['runs']:
        arms=[t['runs'][name] for t in rows]
        matrix=np.array([x['docs'] for x in arms])
        assert (matrix[:,:,0]==lens[None,:]).all()
        assert np.allclose(matrix[:,:,1].sum(axis=1)/lens.sum(),[x['bpb'] for x in arms],atol=1e-10,rtol=0)
        losses[name]=matrix[:,:,1]
        for x,t in zip(arms,rows):
            if name.startswith('bytes-'):
                assert x['updates']==4096
            else:
                assert t['cpu_budget_ns']<=x['train_ns']<=t['cpu_budget_ns']*1.03
        mean=lambda k:st.mean(a[k] for a in arms)
        by_arm[name]=dict(bpb=mean('bpb'),macro=float((matrix[:,:,1]/lens).mean()),
            mean_bytes=mean('updates')*64, train_ms=mean('train_ns')/1e6,
            select_ms=mean('select_ns')/1e6, export_ms=mean('export_ns')/1e6, score_ms=mean('score_ns')/1e6,
            mean_nodes=mean('nodes'),bytes_on_disk=16*mean('nodes'),
            with_pool_ms=(mean('train_ns')+st.mean(meta['pools'][str(t['seed'])]['cpu_ns'] for t in rows)
                          +meta['setup_ns']/len(meta['pools']))/1e6,
            hit=mean('bit_acc'), pool_disagree=mean('pool_votes')/4/(mean('updates')-512),
            selected_disagree=mean('selected_votes')/(mean('updates')-512))
    rng=np.random.default_rng(60317 if main else 70317)
    ns,nd=len(rows),len(lens)
    tw=rng.multinomial(ns,np.ones(ns)/ns,size=BOOT).astype(float)
    dw=rng.multinomial(nd,np.ones(nd)/nd,size=BOOT).astype(float)
    div=ns*(dw@lens)
    contrasts={}
    long=np.arange(nd)!=np.argmax(lens)
    for cap in ('bytes','cpu'):
        for alt in ('high','low'):
            diff=losses[f'{cap}-random']-losses[f'{cap}-{alt}']
            per=diff.sum(axis=1)/lens.sum()
            delta=((tw@diff)*dw).sum(axis=1)/div
            clean=[]
            for row,d in zip(rows,diff):
                keep=np.ones(nd,dtype=bool)
                keep[control[row['seed']]['overlap_docs']]=False
                clean.append(d[keep].sum()/lens[keep].sum())
            contrasts[f'{cap}-{alt}']=dict(mean=float(per.mean()),wins=int((per>0).sum()),per_seed=per.tolist(),
               median=float(np.median(per)),ci=np.quantile(delta,[.025,.975]).tolist(),
               macro=float((diff/lens).mean()),without_longest=float(diff[:,long].sum()/ns/lens[long].sum()),
               without_overlap=float(np.mean(clean)))
    matches=[control[t['seed']] for t in rows]
    matched_bpb=st.mean(x['matched_bpb'] for x in matches)
    refs={arm:np.asarray([x['refs'][arm] for x in matches]).mean(axis=0).tolist() for arm in ('random','high')}
    return dict(n=ns,split=exp['split'],eval_bytes=int(lens.sum()),docs=nd,longest=int(lens.max()),
                retries=sum(len(t['rejected']) for t in rows),overrun=max(t['overshoot'] for t in rows),
                shared_pool_ms=st.mean(meta['pools'][str(t['seed'])]['cpu_ns'] for t in rows)/1e6,
                arms=by_arm,contrasts=contrasts,
                matched=matched_bpb,quantity_penalty=matched_bpb-by_arm['cpu-random']['bpb'],
                composition_penalty=by_arm['cpu-high']['bpb']-matched_bpb,refs=refs,
                documents_with_overlap=len(set(j for x in matches for j in x['overlap_docs'])))


if __name__=='__main__':
    result={p:analysis(p) for p in ('initial','confirm')}
    result['bootstrap_repeats']=BOOT
    (RES/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for p in ('initial','confirm'):
        t=result[p]
        print(p,t['docs'],t['eval_bytes'],t['documents_with_overlap'], t['retries'])
        for c,v in t['contrasts'].items():
            print(c,round(v['mean'],5), v['wins'],[round(f,5) for f in v['ci']],*(round(v[k],5) for k in ['macro','without_longest','without_overlap']))
        print('quantity,composition',t['quantity_penalty'],t['composition_penalty'])
        print(t['refs'])
