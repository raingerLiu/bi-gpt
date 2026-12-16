"""Freeze hashes before joint scoring. Save counts once per pool and group."""
from concurrent.futures import ThreadPoolExecutor
import gzip, json
from train import HERE, RES, OUT, SEEDS, LEVELS, cpu, build, load, save, verify, hashes, digest, run

SPECS=[(m,c) for m,caps in LEVELS.items() for c in caps]
ARMS=['on','off','single']


def main():
    start=cpu()
    fit,labels,data=map(load,('fit','labels','data'))
    verify(fit['sources'])
    verify(labels['sources'])
    models={(t['seed'],t['mb']):t['runs'] for t in fit['trials']}
    assert len(models)==len(LEVELS)*len(SEEDS)
    src=hashes([HERE/'src/score.cpp',HERE/'score.py',RES/'fit.json',RES/'labels.json'])
    build('score',HERE/'src/score.cpp')

    def check():
        for (s,m),runs in models.items():
            for c,files in runs.items():
                for ext,info in files.items():
                    assert digest(OUT/f'{s}.{m}.{c}.{ext}')==info['sha']

    def task(t,core):
        s,name=t['seed'],t['group']
        p=OUT/f'{name}.eval'
        meta=data['groups'][name]
        label=OUT/f'{s}.{name}.labels'
        assert digest(label)==t['sha'] and digest(p)==meta['sha']
        keys=[f'{m}.{c}' for m,c in SPECS]
        lines=iter(run(core,'./score',p,label,*[f'{s}.{k}' for k in keys]).splitlines())
        counts=hits=None
        scores={}
        for k in keys:
            rows=[next(lines).split() for _ in range(meta['docs'])]
            assert all(len(r)==50 for r in rows)
            n=[list(map(int,r[::5])) for r in rows]
            correct=[list(map(int,r[1::5])) for r in rows]
            if counts is None:
                counts=n
                hits=correct
                assert [sum(sum(r[i:i+2]) for r in counts) for i in range(0,10,2)]==t['counts']
            else: assert n==counts and hits==correct
            scores[k]={a:[list(map(float,r[j::5])) for r in rows] for j,a in enumerate(ARMS,2)}
            # No retrieval fires on the no-match half. Store only the
            # complementary losses of the off arm and reconstruct at read.
            for on,off in zip(scores[k]['on'],scores[k]['off'],strict=True):
                assert on[::2]==off[::2]
                del off[::2]
        assert not list(lines)
        print(s,name,'scored',flush=True)
        return dict(seed=s,group=name,counts=counts,hits=hits,overlap=t['overlap'],scores=scores)

    check()
    def work(i):
        return [task(t,(1,9)[i]) for t in labels['trials'][i::2]]
    with ThreadPoolExecutor(2) as ex:
        trials=sorted(sum(ex.map(work,range(2)),[]),key=lambda t:(t['seed'],t['group']))
    check()
    verify(src)
    p=RES/'docs.json.gz'
    p.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    save('score',dict(sources=src,sha=digest(p),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
