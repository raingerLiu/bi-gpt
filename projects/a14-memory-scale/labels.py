"""Freeze analysis strata. No model evaluation or fitting uses these files as features."""
from tempfile import TemporaryDirectory
from pathlib import Path
from train import (A08, HERE, RES, OUT, LEVELS, SEEDS, cpu, run, build, hashes, verify, load, save, digest)


def main():
    start=cpu()
    data=load('data')
    src=hashes([HERE/'labels.py',RES/'data.json',HERE/'src/labels.cpp',A08.parent/'tests/overlap.cpp'])
    build('labels',HERE/'src/labels.cpp')
    build('overlap',A08.parent/'tests/overlap.cpp')
    trials=[]
    for s in SEEDS:
        files=[OUT/f'{s}.{m}.all' for m in LEVELS]
        assert [digest(p) for p in files]==[v['all'] for v in data['pools'][str(s)]['levels'].values()]
        # Ensure strictly nested raw stream prefixes, with each calibration
        # segment reappended only after the final base document.
        buf=b''
        for m,allfile in zip(LEVELS,files):
            base=(OUT/f'{s}.{m}.base').read_bytes()
            assert base.startswith(buf)
            buf=base
            assert allfile.read_bytes().startswith(buf)
        for name,meta in data['groups'].items():
            path=OUT/f'{name}.eval'
            assert digest(path)==meta['sha']
            label=OUT/f'{s}.{name}.labels'
            run(5,'./labels',path,*files,label)
            raw=label.read_bytes()
            assert len(raw)==meta['size'] and raw.count(4)==meta['docs']*7 and max(raw)==4
            with TemporaryDirectory(dir=OUT) as tmp:
                # A08 expects an unused fragment argument. Only retain its
                # exact match flag for the full stream, by document.
                p=Path(tmp)/'dup'
                p.write_bytes(buf[:96])
                rows=[list(map(int,r.split())) for r in run(5,'./overlap',files[-1],p,path).splitlines()]
            assert len(rows)==meta['docs'] and sum(r[0] for r in rows)==meta['size']
            trials.append(dict(seed=s,group=name,sha=digest(label),counts=[raw.count(j) for j in range(5)],
                               overlap=[i for i,v in enumerate(rows) if v[-1]]))
            print(s,name,trials[-1]['counts'],len(trials[-1]['overlap']),flush=True)
    verify(src)
    save('labels',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
