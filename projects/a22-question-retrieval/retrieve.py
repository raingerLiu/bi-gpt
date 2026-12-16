"""Only UTF-8 question text leaves the projection step; freeze before grading."""
from common22 import *
from pilot import parse
from tempfile import TemporaryDirectory
from random import Random
import re


def project():
    out=[]
    for path in QA:
        with path.open('rb') as f:
            for line in f:
                matches=re.findall(rb'"q"\s*:\s*("(?:[^"\\]|\\.)*")',line)
                assert len(matches)==1
                q=json.loads(matches[0])
                assert q and '\n' not in q and '\r' not in q and q.isascii()
                out.append(q)
    assert len(out)==108
    return out


def pairs(queries):
    # Byte-preserving template comparison. The first 55 prompts are the original bank.
    groups=defaultdict(list)
    for i,q in enumerate(queries[:55]):
        for j,m in enumerate(re.finditer('[A-Za-z0-9]+',q)):
            if j>0 and m[0][0].isupper():
                groups[q[:m.start()],q[m.end():]].append((i,m[0]))
    return [[i,j,a,b] for g in groups.values() for k,(i,a) in enumerate(g) for j,b in g[k+1:] if a!=b]


def main():
    start=cpu()
    pilot,model=load('pilot'),load('fit')
    verify(pilot['sources'])
    verify(model['sources'])
    src=hashes(HERE/'PLAN.md',HERE/'retrieve.py',RES/'fit.json',RES/'pilot.json',
               HERE/'src/search.hpp',HERE/'src/search.cpp',HERE/'src/index.hpp')
    width=pilot['width']
    assert width==144
    assert digest(DATA)==TRAIN_SHA and digest(WORK/'index')==model['sha']
    build('search')
    questions=project()
    p=WORK/'questions.txt'
    p.write_bytes(b''.join(q.encode()+b'\n' for q in questions))
    controls=pairs(questions)
    rng=Random(220002)
    order=list(range(len(questions)))
    rng.shuffle(order)
    wrong=[0]*len(questions)
    for i,j in zip(order,order[1:]+order[:1]):wrong[i]=j
    trials={}
    logs=[]
    for w in [width,0,width,0,width,0]:
        file=WORK/f'{w}.txt'
        times=list(map(int,run(23,'./search',DATA,WORK/'index',p,file,w,5).split()))
        assert times[-1]<6*1024**2
        values=list(map(parse,file.read_text().splitlines()))
        assert len(values)==len(questions)
        latencies=[a.pop('ns') for a in values]
        if w in trials:assert values==trials[w]
        trials[w]=values
        logs.append(dict(width=w,log=times,ns=latencies))
        print(w,times,len(controls),sum(not t['rows'] for t in values),flush=True)
    verify(src)
    assert digest(DATA)==TRAIN_SHA and digest(WORK/'index')==model['sha']
    save('frozen',dict(sources=src,width=width,questions=questions,sha=digest(p),pairs=controls,wrong=wrong,
                   results=trials,times=logs,core=23,cpu_ns=cpu()-start))


if __name__=='__main__':main()
