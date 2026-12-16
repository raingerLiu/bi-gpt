"""Use the same extractor and deduplicator on a fresh, disjoint row range."""
from rank import *
import reserve
from tempfile import TemporaryDirectory


def main():
    start=cpu()
    verify(get20('fit')['sources'])
    a08=reserve.A08
    src=sources20(P/'hold.py',A19/'reserve.py',RESULT/'fit.json',RES/'data.json',
                  AUDIT,a08/'tests/overlap.cpp',reserve.A09/'results/data.json',a08/'results/data.json',
                  A17/'results/data.json')
    reserve.FIRST,reserve.END=458752,720896
    assert load('data')['range'][1]==reserve.FIRST
    stats,counts,records,parts,prompts=reserve.reserve()
    subset=[j for j,r in enumerate(records) if r[2]]
    target=[records[j] for j in subset]
    raw=b''.join(bytes([len(prompts[j])])+prompts[j] for j in subset)
    (WORK/'prompts').write_bytes(raw)
    prep=cpu()-start
    build('overlap20',a08/'tests/overlap.cpp')
    with TemporaryDirectory(dir=WORK) as temp:
        path=Path(temp)/'part'
        path.write_bytes(b''.join(parts[j] for j in subset))
        stub=Path(temp)/'stub'
        stub.write_bytes(b'x'*96)
        for s in SEEDS:
            rows=run(5,TMP/'overlap20',OLD/f'{s}.64.all',stub,path).splitlines()
            for t,row in zip(target,rows,strict=True):
                n,_,_,flag=map(int,row.split())
                assert n==t[7]
                t.append(flag)
    verify(src)
    dump('data',dict(sources=src,records=target,range=[reserve.FIRST,reserve.END],stats=stats,
                prompts=digest(WORK/'prompts'),counts=counts,prep_ns=prep,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
