"""Generated four-byte labels from paired, counterfactual document prompts."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json, struct, sys
from train import HERE, RES, ROOT, A11, OUT, cpu, build, run, load, save, hashes, verify, digest
SEED=900
FORMS=('query','paraphrase')
KEYS=('off','near','mid','read')


def main():
    start=cpu()
    src=hashes([A11/'tests/prompts.py',A11/'src/recall.cpp',HERE/'recall.py',RES/'fit.json',A11/'results/recall.json'])
    fit=load('fit')
    verify(fit['sources'])
    build('recall',A11/'src/recall.cpp')
    audit=json.loads((A11/'results/recall.json').read_text())['audit']
    path=ROOT/'.runtime/a11/prompts.jsonl'
    assert digest(path)==audit['sha256']
    samples=list(map(json.loads,path.read_text().splitlines()))
    gate=OUT/f'{SEED}.64.8192.gate'
    tree=OUT/f'{SEED}.64.8192.tree'
    t=next(t for t in fit['trials'] if t['seed']==SEED and t['mb']==64)['runs']['8192']
    assert digest(gate)==t['gate']['sha'] and digest(tree)==t['tree']['sha']
    with TemporaryDirectory(dir=OUT) as tmp:
        prompts=Path(tmp)/'input'
        with prompts.open('wb') as f:
            for a in samples:
                for form in FORMS:
                    for body in a['body']:
                        text=(body+a[form]).encode('ascii')
                        f.write(struct.pack('<I',len(text))+text)
        lines=iter(run(1,'./recall',tree,gate,prompts).splitlines())
    records=[]
    for a in samples:
        item={k:a[k] for k in ['id','band','delay','answers','query','paraphrase']}
        item['results']={}
        for form in FORMS:
            results=[]
            for _ in range(2):
                length,delay,byte,*pred=map(int,next(lines).split())
                results.append(dict(length=length,distance=delay,byte=byte,
                                    output={k:x.to_bytes(4,'big').hex() for k,x in zip(KEYS,pred,strict=True)}))
            for k in ('off','near'): assert results[0]['output'][k]==results[1]['output'][k]
            item['results'][form]=results
        records.append(item)
    assert not list(lines)
    counts={}
    for form in FORMS:
        table=[]
        for band in [0,1,2,None]:
            sub=[a for a in records if band is None or a['band']==band]
            row=dict(band=band,pairs=len(sub))
            for k in KEYS:
                correct=both=changed=0
                for a in sub:
                    x,y=[bytes.fromhex(r['output'][k]) for r in a['results'][form]]
                    u,v=[s.encode() for s in a['answers']]
                    correct+=(x==u)+(y==v)
                    both+=x==u and y==v
                    changed+=x!=y
                row[k]=dict(correct=correct,both=both,changed=changed)
            row['located']=sum(r['distance']==a['delay'] for a in sub for r in a['results'][form])
            table.append(row)
        counts[form]=table
        print(form,[(x['located'],x['read']) for x in table])
    output=RES/'pairs.jsonl'
    output.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records))
    verify(src)
    save('recall',dict(seed=SEED,sources=src,audit=audit,sha=digest(output),counts=counts,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
