"""Additional independent generator streams. Keep them out of timing selection."""
from bench import *
import tempfile
SEEDS=[*range(150001,150005),*range(160001,160006)]
def run_seed(item):
    seed,core=item
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        target=Path(tmp)/'out'
        elapsed,forced=map(int,invoke(core,OUT/'many/stress',*model_args('many'),OUT/'stress.prompt',
                                 10**7,seed,target,'one').split())
        raw=target.read_bytes()
        assert len(raw)==10**7 and raw.decode().encode()==raw
        d=dict(seed=seed,core=core,ns=elapsed,forced=forced,sha=digest(target),**diversity(raw))
        print(d,flush=True)
        return d
def main():
    t=cpu()
    src=bind(*model_files(),HERE/'bench.py',HERE/'stress.py',RES/'full.json')
    verify_models(['many'])
    check('data','small')
    (OUT/'stress.prompt').write_bytes((D/'small').read_bytes()[:32])
    p=setup('many')
    build(p/'stress',p/'generate.cpp')
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(run_seed,[(seed,core) for seed,core in zip(SEEDS,[5,9,15]*3)]))
    verify_models(['many'])
    verify(src)
    put('stress',dict(sources=src,rows=rows,cpu_ns=cpu()-t))
if __name__=='__main__':main()
