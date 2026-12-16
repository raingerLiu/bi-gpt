"""Generated four-byte labels from paired, counterfactual document prompts."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json, struct, sys
from train import HERE, RES, SEEDS, OLD, OUT, TRAIN, cpu, build, run, load, save, hashes, verify, digest
SEED=900
FORMS=('query','paraphrase')
KEYS=('off','near','mid','read')


def main():
    start=cpu()
    src=hashes([HERE/'tests/prompts.py',HERE/'src/recall.cpp',HERE/'recall.py',RES/'fit.json'])
    fit=load('fit')
    verify(fit['sources'])
    build('recall',HERE/'src/recall.cpp')
    audit=json.loads(run(1,sys.executable,'-B',HERE/'tests/prompts.py'))
    path=OUT/'prompts.jsonl'
    assert digest(path)==audit['sha256']
    samples=list(map(json.loads,path.read_text().splitlines()))
    gate=OUT/f'{SEED}.gate'
    tree=TRAIN/f'{SEED}.w.512'
    t=json.loads((OLD/'results/fit.json').read_text())['trials'][SEEDS.index(SEED)]
    assert digest(gate)==fit['trials'][SEEDS.index(SEED)]['sha'] and digest(tree)==t['wide']['sha']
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
