"""Read-only rescoring, with three mutually exclusive history strata."""
from concurrent.futures import ThreadPoolExecutor
import gzip, json
from fit import HERE, RES, OUT, CORES, cpu, build, hashes, load, invoke, verify, digest

GROUPS=('dev','fresh')


def evaluate(t,group,data):
    s=t['seed']
    core=t['core']
    path=OUT/f'{group}.eval'
    assert digest(path)==data['datasets'][group]
    for suffix in ('stream','short'):
        assert digest(OUT/f'{s}.{suffix}')==data['seeds'][str(s)][suffix]
    flags=invoke(core,'./overlap',f'{s}.stream',f'{s}.short',path)
    rows=[list(map(int,x.split())) for x in flags.splitlines()]
    assert all(a==1 or b==0 for _,_,b,a in rows)
    lens=None
    cols={}
    for name,r in t['runs'].items():
        ckpt=OUT/f'{s}.{name}'
        assert digest(ckpt)==r['sha']
        perturb=name=='wide.512'
        names=[name,'cut','reverse'] if perturb else [name]
        raw=invoke(core,'./score',ckpt,path,int(perturb))
        assert digest(ckpt)==r['sha']
        cells=[line.split() for line in raw.splitlines()]
        sizes=[list(map(int,row[:3])) for row in cells]
        assert all(len(row)==3+3*len(names) for row in cells)
        assert list(map(sum,sizes))==[row[0] for row in rows]
        if lens is None: lens=sizes
        else: assert lens==sizes
        for j,k in enumerate(names):
            cols[k]=[list(map(float,r[3*j+3:3*j+6])) for r in cells]
    print('scored',s,group,flush=True)
    return dict(seed=s,group=group,counts=lens,overlap=[row[1:] for row in rows],loss=cols)


def main():
    start=cpu()
    fit=load('fit')
    data=load('data')
    verify(fit['sources'])
    src=hashes([HERE/p for p in ['src/score.cpp','tests/overlap.cpp','score.py','results/fit.json']])
    build('overlap','tests/overlap.cpp')
    build('score','src/score.cpp')
    def work(c):
        return [evaluate(t,g,data) for t in fit['trials'] if t['core']==c for g in GROUPS]
    with ThreadPoolExecutor(len(CORES)) as ex:
        trials=sorted(sum(ex.map(work,CORES),[]),key=lambda t:(t['seed'],t['group']))
    verify(src)
    raw=json.dumps(trials,separators=(',',':')).encode()
    p=RES/'docs.json.gz'
    p.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    meta=dict(sources=src,docs=digest(p),cpu_ns=cpu()-start)
    (RES/'score.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(meta['cpu_ns'])


if __name__=='__main__':
    main()
