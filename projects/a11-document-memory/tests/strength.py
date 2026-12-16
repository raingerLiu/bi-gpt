"""Apply maximum copy strength everywhere. A diagnostic, never a selection arm."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import HERE, OLD, TRAIN, SEEDS, RES, OUT, run, cpu, hashes, load, save, digest, verify, build, parallel


def main():
    start=cpu()
    score=load('score')
    verify(score['sources'])
    verify(load('fit')['sources'])
    assert digest(RES/'docs.json.gz')==score['sha']
    data=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    src=hashes([HERE/'tests/strength.py',RES/'score.json'])
    build('strong',HERE/'src/score.cpp')
    with TemporaryDirectory(dir=OUT) as d:
        gate=Path(d)/'gate'
        gate.write_bytes(bytes([15])*15360)
        def task(s,core):
            r=data[SEEDS.index(s)]
            assert r['seed']==s
            lines=run(core,'./strong',TRAIN/str(s),gate,15,TRAIN/f'{s}.all',OUT/(r['group']+'.eval')).splitlines()
            result=[]
            for v,(_,parts,bands) in zip(lines,r['docs'],strict=True):
                row=list(map(float,v.split()))
                loss=[]
                for i,p in enumerate(parts):
                    j=i*9
                    assert p[:4]==row[j:j+4] and row[j+4]==row[j+8]
                    loss.append(row[j+8])
                result.append(loss)
            return dict(seed=s,bits=result)
        trials=parallel(task,SEEDS)
    p=RES/'strong.json.gz'
    p.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    save('strong',dict(sources=src,sha=digest(p),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
