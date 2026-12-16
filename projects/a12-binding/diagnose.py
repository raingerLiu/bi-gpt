"""After looking at the four templates, stress-test address selection, not training."""
import gzip, json, struct
from pathlib import Path
from tempfile import TemporaryDirectory
from random import Random
from train import HERE, SEEDS, OUT, RES, cpu, hashes, digest, build, load, verify, save, run, frozen, parallel
from recall import MODES


def variants(samples):
    rng=Random(101214)
    out={'digits':[],'letters':[],'punctuation':[],'direct_field':[],'indirect_field':[]}
    for i,r in enumerate(samples):
        key=r['key']
        for j,body in enumerate(r['body']):
            y=r['answers'][j]
            target=body.index(y)
            out['digits'].append((body+r['paraphrase'],target))
            # Replace all four-digit values with the same random substitution alphabet.
            alphabet=rng.sample('abcdefghijklmnopqrstuvwxy',10)
            lower=body.translate(str.maketrans('0123456789',''.join(alphabet)))
            out['letters'].append((lower+r['paraphrase'],target))
            out['punctuation'].append((body+r['paraphrase'][:-1]+': ',target))
        # Two fields, distinct values. Vary only the requested field, and
        # alternate the order in which the two values are given.
        doc=r['body'][0]
        u,v=r['answers']
        pair=[('red',u),('blue',v)]
        fact='Badge '+key+' has '+ ' '.join(f+' '+x for f,x in pair[::1 if i%2 else -1])+'. '
        pos=doc.index(r['query'])
        new=doc[:pos]+fact+doc[pos+len(r['query'])+6:]
        for f,x in pair:
            direct='For '+key+' show '+f+' '
            indirect='For '+key+' record '+f+' code: '
            assert new.count(x)==1
            out['direct_field'].append((new+direct,new.index(x)))
            out['indirect_field'].append((new+indirect,new.index(x)))
    return out


def measure(tree,prior,model,sub,src,core):
    lines=run(core,'./recall',tree,prior,model,src).splitlines()
    rows=[]
    for (text,target),line in zip(sub,lines,strict=True):
        _,gap,distance,_,offset,_,*_=map(int,line.split())
        expected=text[target:target+4].encode()
        row=[len(text)-gap-distance+offset==target]
        row.extend(int(v).to_bytes(4,'big')==expected for v in line.split()[-4:])
        rows.append(row)
    return {name:dict(correct=sum(col),both=sum(x and y for x,y in zip(col[::2],col[1::2])))
            for name,col in zip(('aligned',*MODES),zip(*rows))}


def main():
    start=cpu()
    rec=load('recall')
    verify(rec['sources'])
    src=hashes([HERE/'diagnose.py',RES/'recall.json'])
    build('recall',HERE/'src/recall.cpp')
    path=OUT/'cases.jsonl'
    assert digest(path)==rec['audit']['sha256']
    samples=list(map(json.loads,path.read_text().splitlines()))
    data=variants(samples)
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        for name,sub in data.items():
            with (work/name).open('wb') as f:
                for text,_ in sub:
                    f.write(struct.pack('<I',len(text))+text.encode('ascii'))

        def task(s,core):
            tree,prior=frozen(s)
            path=OUT/f'{s}.model'
            assert digest(path)==load('fit')['trials'][SEEDS.index(s)]['sha']
            backup=work/f'{s}.ablate'
            raw=path.read_bytes()
            # Without position scores, the deterministic tie-breaker picks
            # the largest matching right suffix followed by the closest gap.
            backup.write_bytes(raw[:256]+bytes(1024)+raw[1280:])
            tests={name:measure(tree,prior,path,sub,work/name,core) for name,sub in data.items()}
            tests['no_scores']=measure(tree,prior,backup,data['digits'],work/'digits',core)
            print(s,[r['aligned']['correct'] for r in tests.values()],flush=True)
            return dict(seed=s,tests=tests)
        results=parallel(task,SEEDS)
    verify(src)
    save('diagnostic',dict(trials=results,sources=src,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
