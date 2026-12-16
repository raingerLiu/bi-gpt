"""Retrospective diagnosis. Does the benchmark alone remove the same evidence?"""
from common21 import *
from measure import measure


def main():
    start=cpu()
    frozen=get('freeze')
    verify(frozen['sources'])
    verify(get('coverage')['sources'])
    src=hashes(HERE/'contrast.py',RES/'coverage.json',RES/'freeze.json',HERE/'measure.py',HERE/'src/count.cpp')
    assert digest(WORK/'flags')==frozen['flags']
    mark=(WORK/'flags').read_bytes()
    stream=WORK/'exact.bin'
    counts=Counter()
    removed=Counter()
    first=Counter()
    with stream.open('wb') as f:
        for d,flag in zip(docs(WORK/'pool.bin'),mark,strict=True):
            occ=d.lower().count(b'berlin wall')
            group='exact' if flag&1 else 'fold' if flag&2 else 'short' if flag&4 else 'clean'
            removed[group]+=occ
            if occ:
                for k in (b'the Berlin Wall ',b'The Berlin Wall ',b'the Berlin Wall',b'Berlin Wall'):
                    if k in d:first[k.decode()]+=1
            if flag&1:continue
            f.write(d+SEP)
            counts['bytes']+=len(d)
            counts['docs']+=1
    build('count')
    keys=(WORK/'patterns').read_text().splitlines()
    result=measure(stream,dict(exact=counts),keys)['exact']
    print(counts,removed,first,result['counts']['berlin wall'],flush=True)
    verify(src)
    save('contrast',dict(sources=src,stream_sha=digest(stream),size=counts,excluded=removed,
                         containing=first,result=result,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
