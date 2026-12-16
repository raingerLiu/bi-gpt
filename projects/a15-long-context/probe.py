"""Post-hoc intervention, one pair per suffix. No model access when matching."""
from common import *
from tempfile import TemporaryDirectory
import gzip


def select():
    data=OUT/'hold.eval'
    assert digest(data)==load('data')['hold']['sha']
    seen={}
    pairs=[]
    for i,doc in enumerate(data.read_bytes().split(bytes(8))[:-1]):
        for j in range(11,len(doc)):
            suffix=doc[j-7:j]
            first=seen.get(suffix,False)
            if first is None or (first and (first[0]==i or first[2]==doc[j])):continue
            prompt=doc[j-11:j]
            if prompt[-3:] in prompt[:-1] or (first and first[3]==prompt):continue
            record=(i,j,doc[j],prompt)
            if first:
                seen[suffix]=None
                pairs.append([first,record])
            else:
                seen[suffix]=record
    return pairs


def counts(raw):
    out={}
    for label,cond in [('all',lambda a,b:True),('none',lambda a,b:not (a or b)),
                       ('one',lambda a,b:bool(a)!=bool(b)),('both',lambda a,b:a and b),
                       ('different',lambda a,b:a and b and a!=b)]:
        pairs=[(u,v) for u,v in raw if cond(u[1],v[1])]
        scores=dict(pairs=len(pairs))
        for j,k in enumerate(ARMS,2):
            changed=hits=joint=swapped=0
            for x,y in pairs:
                assert x[0]!=y[0]
                changed+=x[j]!=y[j]
                hits+=(x[j]==x[0])+(y[j]==y[0])
                joint+=x[j]==x[0] and y[j]==y[0]
                swapped+=x[j]==y[0] and y[j]==x[0]
            if k in ('short','big','small'):assert changed==0
            scores[k]=dict(changed=changed,hits=hits,joint=joint,swapped=swapped)
        out[label]=scores
    return out


def main():
    start=cpu()
    src=hashes([HERE/'tests/probe.cpp',HERE/'probe.py',RES/'fit.json',RES/'data.json',RES/'score.json'])
    verify(load('fit')['sources'])
    pairs=select()
    trials=[]
    build('probe',HERE/'tests/probe.cpp')
    with TemporaryDirectory(dir=OUT) as tmp:
        p=Path(tmp)/'prompts'
        p.write_bytes(b''.join(r[3] for pair in pairs for r in pair))
        h=digest(p)
        for s in SEEDS:
            validate(s)
            for d in load('fit')['trials'][str(s)].values():
                for k,v in d['sha'].items():assert digest(OUT/f'{s}.{"long." if k in ("wrong","null") else ""}{k}')==v
            rows=iter(run(5,'./probe',OLD/f'{s}.64',OUT/str(s),p).splitlines())
            raw=[[[r[2],*map(int,next(rows).split())] for r in pair] for pair in pairs]
            assert not list(rows)
            scores=counts(raw)
            print(s,[(k,x['pairs'],x['long']['joint'],x['long']['swapped']) for k,x in scores.items()],flush=True)
            trials.append(dict(seed=s,counts=scores,raw=raw))
    tags=[[r[:2] for r in pair] for pair in pairs]
    path=RES/'probe.json.gz'
    raw=dict(positions=tags,answers=[t.pop('raw') for t in trials])
    path.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0))
    verify(src)
    save('probe',dict(sources=src,trials=trials,prompts=h,sha=digest(path),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
