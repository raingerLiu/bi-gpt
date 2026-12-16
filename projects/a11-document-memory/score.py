"""Paired scoring of one frozen gate with and without causal access to each range."""
from tempfile import TemporaryDirectory
from pathlib import Path
import gzip, json
from train import (HERE, A08, RES, OLD, TRAIN, OUT, DEV, SEEDS, cpu, load, save, build, run, hashes,
                   verify, digest, parallel, check)
ARMS=('off','single','full','fixed','near','mid','replace','read')


def main():
    start=cpu()
    data,fit=map(load,('data','fit'))
    verify(fit['sources'])
    old=json.loads((OLD/'results/data.json').read_text())
    trees=json.loads((OLD/'results/fit.json').read_text())['trials']
    src=hashes([HERE/'score.py',HERE/'src/score.cpp',A08.parent/'tests/overlap.cpp',RES/'fit.json'])
    build('overlap',A08.parent/'tests/overlap.cpp')
    build('score',HERE/'src/score.cpp')

    def task(s,core):
        group='dev' if s in DEV else 'hold'
        path=OUT/f'{group}.eval'
        stream=TRAIN/f'{s}.all'
        meta=data['groups'][group]
        assert digest(path)==meta['sha']
        i=SEEDS.index(s)
        r=fit['trials'][i]
        gate=OUT/f'{s}.gate'
        check(s,trees[i],data,old)
        assert digest(gate)==r['sha']
        with TemporaryDirectory(dir=OUT) as d:
            p=Path(d)/'dup'
            p.write_bytes(stream.read_bytes()[:96])
            flags=run(core,'./overlap',stream,p,path).splitlines()
        lines=run(core,'./score',TRAIN/str(s),gate,r['fixed'],stream,path).splitlines()
        assert len(lines)==meta['docs']
        docs=[]
        for f,line in zip(flags,lines,strict=True):
            n,_,_,flag=map(int,f.split())
            v=line.split()
            assert len(v)==51
            parts=[[int(v[j]),*map(float,v[j+1:j+9])] for j in range(0,27,9)]
            bands=[[int(v[j]),int(v[j+1]),*map(float,v[j+2:j+4])] for j in range(27,51,4)]
            assert sum(r[0] for r in parts)==sum(r[0] for r in bands)==n
            assert abs(sum(r[1]-r[-1] for r in parts)-sum(r[2] for r in bands))<1e-5
            docs.append([flag,parts,bands])
        assert sum(sum(r[0] for r in p) for _,p,_ in docs)==meta['size']
        assert digest(gate)==r['sha']
        check(s,trees[i],data,old)
        print(s,group,flush=True)
        return dict(seed=s,group=group,docs=docs)

    trials=parallel(task,SEEDS)
    verify(src)
    p=RES/'docs.json.gz'
    p.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    save('score',dict(sources=src,arms=ARMS,sha=digest(p),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
