"""Joint read-only scoring. Neither suffix bin nor overlap enters predictions."""
from tempfile import TemporaryDirectory
from pathlib import Path
import gzip, json
from train import HERE, OUT, OLD, RES, SEEDS, DEV, build, run, cpu, hashes, verify, digest, load, save, parallel

ARMS=('short','wide','half','fixed','first','second','gate','single','full')
BINS=('low','risk','mid','seen','start')
CHECKPOINTS=dict(short='n.128',wide='w.512',single='w.644',full='full.644')


def check_frozen(s,t,g,data):
    assert t['seed']==g['seed']==s
    for name in ['base','cal','all']:
        assert digest(OUT/f'{s}.{name}')==data['seeds'][str(s)][name]
    for key,suffix in CHECKPOINTS.items():
        assert digest(OUT/f'{s}.{suffix}')==t[key]['sha']
    for suffix,sha in g['sha'].items():
        assert digest(OUT/f'{s}.{suffix}')==sha


def main():
    start=cpu()
    data,fit,gates=map(load,('data','fit','gates'))
    verify(fit['sources'])
    verify(gates['sources'])
    src=hashes([HERE/'score.py',HERE/'src/score.cpp',OLD/'tests/overlap.cpp',RES/'gates.json'])
    build('score',HERE/'src/score.cpp')
    build('overlap',OLD/'tests/overlap.cpp')

    def task(s,core):
        group='dev' if s in DEV else 'hold'
        path=OUT/f'{group}.eval'
        assert digest(path)==data['evals'][group]
        i=SEEDS.index(s)
        t,g=fit['trials'][i],gates['trials'][i]
        check_frozen(s,t,g,data)
        # The old audit takes a second file of 96-byte fragments. Supply a
        # duplicate of the first 96 bytes and use only its full-stream column.
        with TemporaryDirectory(dir=OUT) as tmp:
            snippet=Path(tmp)/'example'
            snippet.write_bytes((OUT/f'{s}.base').read_bytes()[:96])
            flags=run(core,'./overlap',f'{s}.all',snippet,path).splitlines()
        records=run(core,'./score',s,g['fixed'],path).splitlines()
        assert len(records)==(605 if group=='dev' else 768)
        docs=[]
        for line,row in zip(flags,records,strict=True):
            n,_,_,hit=map(int,line.split())
            fields=row.split()
            assert len(fields)==200
            bins=[]
            for j in range(0,200,20):
                a=[int(fields[j]),*map(float,fields[j+1:j+10]),*map(int,fields[j+10:j+20])]
                assert sum(a[10:])==a[0]*8
                bins.append(a)
            for col in range(10):
                x,y=(sum(a[col] for a in seg) for seg in (bins[:5],bins[5:]))
                assert abs(x-y)<1e-5 and (col or x==n)
            docs.append([hit,bins])
        check_frozen(s,t,g,data)
        print(s,group,'complete',flush=True)
        return dict(seed=s,group=group,docs=docs)

    rows=parallel(task,SEEDS)
    verify(src)
    file=RES/'docs.json.gz'
    file.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    save('score',dict(sources=src,arms=ARMS,bins=BINS,docs=digest(file),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
