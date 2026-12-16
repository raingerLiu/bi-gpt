"""Read-only per-document scoring and traversal counters."""
import gzip, json
from pathlib import Path
from tempfile import TemporaryDirectory
from prepare import DEV
from train import (HERE, RES, OUT, TRAIN, A08, ARMS, CAPS, SEEDS, load, save, build, run,
                   parallel, hashes, verify, digest, cpu)

NAMES=tuple(f'{arm}.{cap}' for cap in CAPS for arm in ARMS)


def main():
    start=cpu()
    fit,data=map(load,('fit','data'))
    verify(fit['sources'])
    src=hashes([HERE/'score.py',HERE/'src/score.cpp',A08/'tests/overlap.cpp',RES/'fit.json'])
    build('score',HERE/'src/score.cpp')
    build('overlap',A08/'tests/overlap.cpp')

    def task(s,core):
        group='dev' if s in DEV else 'hold'
        meta=data['groups'][group]
        path=OUT/f'{group}.eval'
        stream=TRAIN/f'{s}.all'
        assert digest(path)==meta['sha'] and digest(stream)==data['pools'][str(s)]
        r=fit['trials'][SEEDS.index(s)]
        assert s==r['seed']
        files=[OUT/f'{s}.{k}' for k in NAMES]
        def check():
            assert all(digest(p)==r['runs'][k]['sha'] for p,k in zip(files,NAMES,strict=True))
        check()
        with TemporaryDirectory(dir=OUT) as d:
            # A08 also requires a fragment argument. Only use its full-stream flag.
            dup=Path(d)/'dup'
            dup.write_bytes(stream.read_bytes()[:96])
            flags=[list(map(int,line.split())) for line in run(core,'./overlap',stream,dup,path).splitlines()]
        lines=iter(run(core,'./score',stream,path,*files).splitlines())
        def take(n,func=int):
            a=list(map(func,next(lines).split()))
            assert len(a)==n
            return a
        counts=[take(5) for _ in range(meta['docs'])]
        assert list(map(sum,counts))==[row[0] for row in flags] and sum(map(sum,counts))==meta['size']
        loss,stats={},{}
        for key in NAMES:
            loss[key]=[take(5,float) for _ in counts]
            reads,ops=take(128),take(128)
            depth=[take(25),take(25)]
            assert sum(ops)==sum(map(sum,depth))
            assert r['runs'][key]['size']==16+4*(256+2*sum(ops))+(0 if key.startswith('raw') else 256)
            stats[key]=dict(reads=reads,ops=ops,depth=depth)
        assert not list(lines)
        check()
        print('scored',s,flush=True)
        return dict(seed=s,group=group,counts=counts,overlap=[row[-1] for row in flags],loss=loss,stats=stats)

    trials=parallel(task)
    verify(src)
    p=RES/'docs.json.gz'
    p.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    save('score',dict(sources=src,docs=digest(p),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
