from common22 import *
import re
from random import Random
from tempfile import TemporaryDirectory

WIDTHS=(0,80,144,224)
WORD=re.compile(rb'[A-Za-z0-9]+')


def features(row):
    for m in WORD.finditer(row):
        w=m[0].lower()
        if 3<=len(w)<=32:
            yield m.start(),w[:-1] if len(w)>4 and w.endswith(b's') and not w.endswith(b'ss') else w,w


def prompts(docs):
    freq=Counter()
    for doc in docs:
        freq.update({s for _,s,w in features(doc)})
    terms=sorted(freq)
    rng=Random(220001)
    samples=[]
    for i,doc in enumerate(docs):
        if len(doc)<160:continue
        for _ in range(2):
            start=rng.randrange(len(doc)-159)
            keys={}
            for j,s,w in features(doc):
                if start<=j and j+len(w)<=start+160 and freq[s]>=2:keys.setdefault(s,(j,w))
            if len(keys)<3:continue
            query=[w for j,w in sorted(rng.sample(list(keys.values()),3))]
            query.insert(rng.randrange(4),rng.choice(terms))
            samples.append((i,start+80,b' '.join(query)))
    return samples


def parse(r):
    fields=r.split()
    t,n,z,k=map(int,fields[:4])
    keys=[[fields[4+2*j],int(fields[5+2*j])] for j in range(k)]
    values=fields[4+2*k:]
    assert len(values)%7==0
    return dict(ns=t,hits=n,skip=z,keys=keys,rows=[list(map(int,values[j:j+7])) for j in range(0,len(values),7)])


def main():
    start=cpu()
    assert digest(DEV)==DEV_SHA
    src=hashes(HERE/'PILOT.md',HERE/'pilot.py',HERE/'src/index.hpp',HERE/'src/build.cpp',
               HERE/'src/search.cpp',HERE/'src/search.hpp')
    samples=prompts(DEV.read_bytes().split(SEP)[:-1])
    build('build')
    build('search')
    scores=[]
    with TemporaryDirectory(dir=WORK) as d:
        tmp=Path(d)
        q=tmp/'queries'
        q.write_bytes(b''.join(w+b'\n' for i,j,w in samples))
        run(5,'./build',DEV,tmp/'idx')
        for width in WIDTHS:
            run(5,'./search',DEV,tmp/'idx',q,tmp/'out',width,5)
            ranks=[]
            for (i,j,w),r in zip(samples,(tmp/'out').read_text().splitlines(),strict=True):
                values=parse(r)['rows']
                rank=next((k for k,v in enumerate(values,1) if v[0]==i and v[1]<=j<v[2]),0)
                ranks.append(rank)
            scores.append(dict(width=width,first=ranks.count(1),five=sum(bool(r) for r in ranks),ranks=ranks))
        h=digest(q)
    selected=max(scores,key=lambda r:(r['first'],r['five'],-r['width']))['width']
    print(len(samples),[(r['width'],r['first'],r['five']) for r in scores],selected)
    verify(src)
    save('pilot',dict(sources=src,n=len(samples),sha=h,dev=DEV_SHA,results=scores,width=selected,cpu_ns=cpu()-start))


if __name__=='__main__':main()
