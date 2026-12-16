"""Post-hoc readout with the learned ranking removed, keeping all else fixed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import HERE, RES, TRAIN, OUT, SEEDS, load, save, cpu, run, digest, verify, hashes, parallel, build, frozen


def main():
    start=cpu()
    score=load('score')
    verify(score['sources'])
    verify(load('fit')['sources'])
    src=hashes([HERE/'tests/ablate.py',RES/'score.json'])
    assert digest(RES/'docs.json.gz')==score['sha']
    rows=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    build('ablate',HERE/'src/score.cpp')
    def task(s,core):
        tree,prior=frozen(s)
        orig=OUT/f'{s}.model'
        i=SEEDS.index(s)
        assert digest(orig)==load('fit')['trials'][i]['sha']
        r=rows[i]
        assert r['seed']==s
        with TemporaryDirectory(dir=OUT) as d:
            alt=Path(d)/'noscores'
            blob=orig.read_bytes()
            alt.write_bytes(blob[:256]+bytes(1024)+blob[1280:])
            lines=run(core,'./ablate',tree,TRAIN/f'{s}.full.644',prior,alt,TRAIN/f'{s}.all',
                      OUT/f"{r['group']}.eval").splitlines()
        docs=[]
        for (_,parts,_),line in zip(r['docs'],lines,strict=True):
            fields=list(map(float,line.split()))
            for j in range(3):
                # Random ranking and offset are independent of the score table.
                assert fields[j*8:j*8+5]==parts[j][:5]
            docs.append([fields[j*8+6] for j in range(3)])
        return dict(seed=s,docs=docs)
    result=parallel(task,SEEDS)
    path=RES/'ablation.json.gz'
    path.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0))
    save('ablation',dict(sha=digest(path),sources=src,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
