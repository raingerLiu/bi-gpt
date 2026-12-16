"""Freeze matched controls and score every byte, resetting the plan per document."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,json
from train import (HERE, A08, A11, A12, RES, TRAIN, OUT, DEV, SEEDS, cpu, load, save, build, run, hashes,
                   verify, digest, parallel, frozen)
ARMS=('base','bridge','span','structure','maxgain','step')


def main():
    start=cpu()
    data=load('data')
    assert data['plan']==digest(HERE/'PLAN.md') and data['script']==digest(HERE/'prepare.py')
    verify(json.loads((A12/'results/fit.json').read_text())['sources'])
    src=hashes([HERE/p for p in ('PLAN.md','src/span.hpp','src/policy.hpp','src/score.cpp','score.py',
            'train.py','results/data.json','results/pilot.json','pilot.py','tests/probe.cpp',
            'tests/caliper.cpp','tests/cases.py')]+[A08.parent/'tests/overlap.cpp',A11/'src/memory.hpp',
            A12/'src/bridge.hpp',A12/'results/fit.json',A12/'results/data.json'])
    for s in SEEDS: frozen(s)
    build('overlap',A08.parent/'tests/overlap.cpp')
    build('score',HERE/'src/score.cpp')

    def task(s,core):
        group='dev' if s in DEV else 'hold'
        path=OUT/f'{group}.eval'
        stream=TRAIN/f'{s}.all'
        assert digest(stream)==data['pools'][str(s)] and digest(path)==data['groups'][group]['sha']
        with TemporaryDirectory(dir=OUT) as d:
            p=Path(d)/'dup'
            p.write_bytes(stream.read_bytes()[:96])
            flags=run(core,'./overlap',stream,p,path).splitlines()
        meta,*lines=run(core,'./score',*frozen(s),stream,path).splitlines()
        budget,journal,decision=map(int,meta.split())
        assert budget<=644*1024
        docs=[]
        for f,line in zip(flags,lines,strict=True):
            n,_,_,flag=map(int,f.split())
            v=line.split()
            assert len(v)==42
            parts=[[int(v[j]),*map(float,v[j+1:j+7])] for j in range(0,21,7)]
            counts=[list(map(int,v[j:j+4])) for j in range(21,37,4)]
            assert sum(a[0] for a in parts)==n
            assert abs(sum(a[1]-a[3] for a in parts)-float(v[40]))/n<1e-9
            docs.append([flag,parts,counts,[*map(int,v[37:40]),*map(float,v[40:])]])
        assert len(docs)==data['groups'][group]['docs']
        print(s,group,flush=True)
        return dict(seed=s,group=group,docs=docs,budget=budget,journal=journal,decision=decision)

    trials=parallel(task,SEEDS)
    verify(src)
    p=RES/'docs.json.gz'
    p.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    save('score',dict(sources=src,arms=ARMS,sha=digest(p),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
