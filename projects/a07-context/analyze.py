"""Independent score replay, gain attribution, paired uncertainty."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json, subprocess
import numpy as np
from run import HERE, PREV, RES, DATA, OUT, digest, invoke, sources, usage, ORDER, ARMS


def verify(matrix):
    audit=json.loads(invoke(1,sys.executable,'-B',HERE/'tests/replay.py'))
    checks=[]
    with TemporaryDirectory(dir=OUT) as work:
        for key,v in audit.items():
            trial=next(t for t in matrix['trials'] if str(t['seed'])==key)
            assert v['checkpoint_sha256']==trial['runs']['match']['sha']
            n=v['scores']['match']['bytes']
            doc=Path(work)/'snippet'
            doc.write_bytes((DATA/f"{v['group']}.eval").read_bytes()[:n]+bytes(8))
            row=invoke(1,'./score',*[f'{key}.{a}' for a in ARMS],doc).split()
            assert int(row[0])==n
            for arm,x in v['scores'].items():
                assert x['bytes']==n
                checks.append(abs(x['bits']-float(row[1+ORDER.index(arm)]))/n)
    refit=audit['600']['recomputed_gates']
    assert not refit['float_differences'] and not refit['ideal_q18_differences']
    assert len(checks)==15 and max(checks)<1e-9
    return dict(audit=audit,checks=len(checks),max_bpb_error=max(checks))


def summarize(group,trials,pools):
    x=np.array([t['docs'] for t in trials])
    lens=x[0,:,0]
    n,d=x.shape[:2]
    assert np.all(x[:,:,0]==lens) and lens.sum()==pools['datasets'][group]['size']
    losses={arm:x[:,:,j+1] for j,arm in enumerate(ORDER)}
    rng=np.random.default_rng(7012+trials[0]['seed'])
    ss=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dd=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)
    weights=n*(dd@lens)
    keep=np.arange(d)!=lens.argmax()
    mask=np.ones((n,d),dtype=bool)
    for i,t in enumerate(trials):
        for seed in t['ids']:
            mask[i,pools['seeds'][str(seed)]['overlap_docs']]=False
    models={}
    for arm,raw in losses.items():
        diff=raw-losses['match']
        delta=diff.sum(axis=1)/lens.sum()
        boot=((ss@diff)*dd).sum(axis=1)/weights
        row=dict(bpb=float(raw.sum()/n/lens.sum()),delta=float(delta.mean()),wins=int((delta>0).sum()),
                 per_seed_bpb=(raw.sum(axis=1)/lens.sum()).tolist(),
                 ci=np.quantile(boot,[.025,.975]).tolist(),macro=float((diff/lens).mean()),
                 clean=float(((diff*mask).sum(axis=1)/(mask@lens)).mean()),
                 drop_long=float(diff[:,keep].sum()/n/lens[keep].sum()))
        if arm in ARMS:
            row.update(mean_train_ms=float(np.mean([sum(t['runs'][arm]['ns']) for t in trials])/1e6))
        models[arm]=row
    bins=[]
    for i,t in enumerate(trials):
        p=OUT/f"{t['seed']}.match"
        assert digest(p)==t['runs']['match']['sha']
        b=np.array([list(map(float,row.split())) for row in invoke(1,'./attribute',p,DATA/f'{group}.eval').splitlines()])
        assert b[:,0].sum()==lens.sum()
        assert abs(b[:,3].sum()-(losses['local'][i]-losses['match'][i]).sum())<1e-5
        bins.append(b)
    b=np.sum(bins,axis=0)
    by_len=[dict(length=k,coverage=r[0]/b[:,0].sum(),copy_rate=r[1]/r[0],changed=r[2]/r[0],
                 gain_bpb=r[3]/b[:,0].sum(),hit_gain_bpb=r[4]/b[:,0].sum())
            for k,r in zip(['0','1','2','3','4','5–7','8+'],b)]
    passed=models['local']['delta']>=.03 and models['local']['wins']*4>=3*n and all(
        models[a]['ci'][0]>0 for a in ('local','cut8','rotate'))
    print(group,models['local']['delta'],models['local']['ci'],models['rotate']['ci'],
          'length >=4',b[4:,0].sum()/b[:,0].sum(),b[4:,3].sum()/b[:,3].sum())
    return dict(n=n,docs=d,size=int(lens.sum()),pass_gate=passed,excluded=int((~mask).sum()),
                models=models,by_length=by_len)


def main():
    start=usage()
    m=json.loads((RES/'matrix.json').read_text())
    assert sources()==m['sources'] and tuple(m['order'])==ORDER
    pools=json.loads((PREV/'results/pools.json').read_text())
    result=verify(m)
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I../a06-byte-gates/src','-Isrc','tests/attribute.cpp','-o',OUT/'attribute'],cwd=HERE,check=True)
    result['groups']={g:summarize(g,[t for t in m['trials'] if t['group']==g],pools)
                      for g in ('even','odd','fresh')}
    for name in ['cost','text']:
        meta=json.loads((RES/f'{name}.json').read_text())
        assert meta['matrix']==digest(RES/'matrix.json')
        assert meta['script']==digest(HERE/('generate.py' if name=='text' else 'cost.py'))
    result['sources']={p:digest(HERE/p) for p in ['tests/replay.py','tests/attribute.cpp','analyze.py',
                        'results/delay.txt','results/tasks.json','results/text.json','results/cost.json','results/matrix.json']}
    result['cpu_ns']=usage()-start
    print('replay error',result['max_bpb_error'])
    (RES/'summary.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
