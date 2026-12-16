"""Audit frozen models and compute paired development statistics."""
import gzip, json, sys
import numpy as np
from fit import HERE, RES, ROOT, OUT, SEEDS, load, verify, hashes, digest, invoke, cpu
from score import GROUPS


def unzip(name,sha):
    path=RES/(name+'.json.gz')
    assert digest(path)==sha
    return json.loads(gzip.decompress(path.read_bytes()))


def audit(rows,suffix,fit):
    replay=json.loads(invoke(1,sys.executable,'-B',HERE/'tests/replay.py'))
    err=[]
    for k,m in replay['models'].items():
        seed,key=k.split('.',1)
        assert m['sha256']==fit[int(seed)]['runs'][key]['sha']
    for a in replay['checks']:
        seed,key=a['model'].split('.',1)
        t=rows[int(seed),a['group']]
        i=a['index']
        assert a['bytes']==t['counts'][i]
        label=key if a['mode']=='original' else a['mode']
        for n,x,y in zip(a['bytes'],a['bits'],t['loss'][label][i],strict=True):
            err.append(abs(x-y)/max(1,n))
    assert len(err)==240 and max(err)<1e-10
    # Independent training suffix lookup via direct bytes slicing and exact set
    # membership. Count only windows with a target before the document ends.
    indices=sorted({(a['group'],a['index']) for a in replay['checks']})
    snippets={(g,i):(OUT/f'{g}.eval').read_bytes().split(bytes(8))[i] for g,i in indices}
    query={doc[i-7:i] for doc in snippets.values() for i in range(7,len(doc))}
    seen=set()
    raw=(OUT/'810.stream').read_bytes()
    assert digest(OUT/'810.stream')==load('data')['seeds']['810']['stream']
    for doc in raw.split(bytes(8))[:-1]:
        for i in range(7,len(doc)):
            h=doc[i-7:i]
            if h in query: seen.add(h)
    for (g,i),doc in snippets.items():
        actual=sum(doc[j-7:j] in seen for j in range(7,len(doc)))
        assert actual==suffix['810'][i+(605 if g=='fresh' else 0)][7][0]
    return dict(models=replay['models'],segments=len(err),max_error=max(err),
                suffix_queries=len(query),suffix_hits=len(seen),suffix_docs=indices)


def analyze(g,rows,suffix,fit):
    counts=np.array(rows[0]['counts'])
    n=len(rows)
    d=len(counts)
    assert all(np.array_equal(t['counts'],counts) for t in rows)
    lens=counts.sum(axis=1)
    assert (d,int(lens.sum()))==((605,2272830) if g=='dev' else (511,1661403))
    losses={k:np.array([t['loss'][k] for t in rows]) for k in rows[0]['loss']}
    overlap=np.array([t['overlap'] for t in rows],dtype=bool)
    clean=~overlap[:,:,2]
    rng=np.random.default_rng(8181+d)
    sw=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    dw=rng.multinomial(d,np.ones(d)/d,size=10000).astype(float)

    def paired(a,b,weights,keep=clean):
        delta=a-b
        if weights.ndim==1:
            weights=np.broadcast_to(weights,delta.shape)
        trials=delta.sum(1)/weights.sum(1)
        boot=((sw@delta)*dw).sum(1)/((sw@weights)*dw).sum(1)
        filt=keep & (weights>0)
        macro=(delta[weights>0]/weights[weights>0]).mean()
        select=np.arange(d)!=lens.argmax()
        return dict(gain=float(trials.mean()),wins=int(sum(trials>0)),by_seed=trials.tolist(),
                    macro=float(macro),ci=np.quantile(boot,[.025,.975]).tolist(),
                    clean=float(((delta*filt).sum(1)/(weights*filt).sum(1)).mean()),
                    trim=float((delta[:,select].sum(1)/weights[:,select].sum(1)).mean()))

    def compare(a,b,idx=None,keep=clean):
        if idx is None:
            return paired(losses[a].sum(2),losses[b].sum(2),lens,keep)
        return paired(losses[a][:,:,idx],losses[b][:,:,idx],counts[:,idx],keep)

    analysis=dict(
        sample=compare('small.128','short.128',keep=~overlap[:,:,:2].any(2)),
        data=compare('small.128','near.128'),
        capacity=compare('near.128','near.512'),
        width=compare('near.512','wide.512'),
        other=compare('near.512','wide.512',1),
        repeat=compare('near.512','wide.512',2),
        small_width=compare('near.128','wide.128'),
        capacity_wide=compare('wide.128','wide.512'),
        extra=compare('wide.512','wide.2048'),
        extra_near=compare('near.512','near.2048'),
        cut=compare('cut','wide.512'),
        reverse=compare('reverse','wide.512'))
    passed=all(analysis[k]['gain']>=.02 and analysis[k]['wins']>=5 and analysis[k]['ci'][0]>0
               and analysis[k]['clean']>0 for k in ('width','other'))
    passed &= analysis['reverse']['gain']>0 and all(t['runs'][k]['size']==524288
              for t in fit.values() for k in ('near.512','wide.512'))
    scores={k:dict(bpb=float(a.sum()/n/lens.sum()),parts=(a.sum((0,1))/n/counts.sum(0)).tolist())
            for k,a in losses.items()}
    # The suffix partitions are post hoc. Denominators depend on the training pool.
    offset=605 if g=='fresh' else 0
    values=np.array([suffix[str(t['seed'])][offset:offset+d] for t in rows])
    assert np.all(values[:,:,:,0].sum(2)==lens)
    for j,k in enumerate(['near.512','wide.512']):
        assert np.max(abs(values[:,:,:,j+1].sum(2)-losses[k].sum(2)))<1e-5
    slices={}
    for label,idx in [('zero_to_two',[0,1,2]),('three_four',[3,4]),('five_six',[5,6]),
                      ('seen',[7]),('start',[8]),('unseen',list(range(7)))]:
        total=values[:,:,idx,:].sum(2)
        w,a,b=total.transpose(2,0,1)
        info=paired(a,b,w)
        info.update(fraction=float(w.sum()/n/lens.sum()),share=float((a-b).sum()/n/lens.sum()/analysis['width']['gain']),
                    near=float((a.sum(1)/w.sum(1)).mean()),wide=float((b.sum(1)/w.sum(1)).mean()))
        slices[label]=info
    return dict(docs=d,bytes=int(lens.sum()),counts=counts.sum(0).tolist(),
                overlaps=overlap.sum(1).tolist(),passed=passed,scores=scores,tests=analysis,slices=slices)


def questions(bench):
    qa=[json.loads(s) for s in (RES/'qa.jsonl').read_text().splitlines()]
    questions={q['id']:q['q'] for bank in ('base','gen') for q in map(json.loads,
        (ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines())}
    assert len(qa)==len(questions)==108 and bench['qa']==digest(RES/'qa.jsonl')
    out={}
    for bank in ('base','gen'):
        sub=[q for q in qa if q['bank']==bank]
        out[bank]=dict(n=len(sub),overlap=sum(q['overlap16'] for q in sub),
                       rare=sum(q['frequency']<20 for q in sub),models={})
    for k,m in bench['models'].items():
        path=OUT/f'810.{k}'
        assert digest(path)==m['sha']
        raw=path.read_bytes()
        width=int.from_bytes(raw[4:8],'little')
        nodes=memoryview(raw)[16:].cast('I')
        # Compare all 255 conditional Q16 outputs before drawing the first byte.
        def dist(h):
            def read(p):
                x=nodes[p]
                while x>>31:
                    x=nodes[(x&0xffffff)+((h>>(x>>24&63))&1)]
                return x
            return tuple(read(i) for i in range(1,256))
        for bank in out:
            sub=[q for q in qa if q['bank']==bank]
            histories={int.from_bytes((b'Q: '+questions[q['id']].encode()+b'\nA: ')[-width:],'big') for q in sub}
            res=[q['answers'][k] for q in sub]
            out[bank]['models'][k]=dict(hits=sum(x['hit'] for x in res),answers=len({x['answer'] for x in res}),
                histories=len(histories),vectors=len({dist(h) for h in histories}),example=res[0]['answer'])
    return out


def main():
    start=cpu()
    fit,score,novel,bench=map(load,('fit','score','novelty','bench'))
    for m in (fit,score,novel,bench): verify(m['sources'])
    fits={t['seed']:t for t in fit['trials']}
    assert tuple(fits)==SEEDS
    rows={(t['seed'],t['group']):t for t in unzip('docs',score['docs'])}
    suffix=unzip('suffix',novel['sha'])
    result=dict(audit=audit(rows,suffix,fits),qa=questions(bench))
    result['groups']={g:analyze(g,[rows[s,g] for s in SEEDS],suffix,fits) for g in GROUPS}
    result['models']={k:dict(kib=[f['runs'][k]['size']/1024 for f in fits.values()],
                      mean_train_s=float(np.mean([sum(f['runs'][k]['ns'])/1e9 for f in fits.values()])))
                      for k in fits[810]['runs']}
    result['sources']=hashes([HERE/'analyze.py',HERE/'tests/replay.py',RES/'bench.json',RES/'novelty.json'])
    result['cpu_ns']=cpu()-start
    (RES/'summary.json').write_text(json.dumps(result,indent=1)+'\n')
    print(result['audit']['max_error'],result['qa'])
    for g,x in result['groups'].items():
        print(g,x['passed'],[(k,t['gain'],t['ci']) for k,t in x['slices'].items()])


if __name__=='__main__':
    main()
