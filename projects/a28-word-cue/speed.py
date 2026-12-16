from train import *
from bench import diversity
from statistics import median
from concurrent.futures import ThreadPoolExecutor
N=10**7
SEED=0xD459A721
MORE=[*range(150001,150005),*range(160001,160006)]
def generate(job):
    seed,core,n=job
    target=W28/('speed.'+str(seed))
    elapsed,forced=map(int,invoke(core,W28/'respond',*baseline(),W28/'cap',W28/'prompt',n,seed,target,1).split())
    v=target.read_bytes()
    assert len(v)==n and v.decode().encode()==v
    out=dict(seed=seed,core=core,ns=elapsed,forced=forced,sha=digest(target))
    print(seed,n,elapsed,forced,flush=True)
    return out
def main(mode):
    t=cpu()
    src=sources28(HERE28/'speed.py',HERE28/'train.py',HERE28/'src/respond.cpp',HERE28/'src/link.hpp',
                  R28/'train.json',A26/'bench.py',RES/'bench_main.json')
    pinned()
    if mode=='timing':
        compile28('respond')
        check('data','small')
        prefix=(D/'small').read_bytes()[:32]
        assert hashlib.sha256(prefix).hexdigest()==get('bench_main')['prompt']
        (W28/'prompt').write_bytes(prefix+SEP)
        generate((SEED,23,32768))
        rows=[generate((SEED,23,N)) for _ in range(3)]
        assert len({x['sha'] for x in rows})==1
        logs=[dict(rows[0],**diversity((W28/('speed.'+str(SEED))).read_bytes()))]
    else:
        assert mode=='stress'
        with ThreadPoolExecutor(3) as pool:
            rows=list(pool.map(generate,[(s,c,N) for s,c in zip(MORE,[5,9,15]*3)]))
        logs=[dict(r,**diversity((W28/('speed.'+str(r['seed']))).read_bytes())) for r in rows]
    pinned()
    verify(src)
    record(mode,dict(sources=src,n=N,rows=rows,streams=logs,us=median(r['ns'] for r in rows)/N/1000,cpu_ns=cpu()-t))
if __name__=='__main__':main(sys.argv[1])
