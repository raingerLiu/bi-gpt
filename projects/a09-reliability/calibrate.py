"""Use calibration streams only. Deploy near + supported wide + final table."""
import os
from train import HERE, RES, OUT, SEEDS, cpu, build, run, parallel, load, save, digest, hashes, verify

FILES=('supported','gate','first','second')


def calibrate(core,s,near,wide,prefix):
    info=run(core,'./calibrate',near,wide,f'{s}.base',f'{s}.cal',prefix)
    mark,learn,action,peak,*cost=map(int,info.split())
    assert len(cost)==10 and action==cost.index(min(cost))
    paths={k:OUT/f'{prefix}.{k}' for k in FILES}
    size=sum(p.stat().st_size for p in (OUT/near,paths['supported'],paths['gate']))
    assert size==644*1024
    return dict(ns=[mark,learn],fixed=action,peak=peak,q18=cost,size=size,
                sha={k:digest(p) for k,p in paths.items()})


def main():
    os.umask(0o077)
    start=cpu()
    data,fit=load('data'),load('fit')
    verify(fit['sources'])
    src=hashes([HERE/'calibrate.py',HERE/'src/gate.hpp',HERE/'src/calibrate.cpp',RES/'fit.json'])
    build('calibrate',HERE/'src/calibrate.cpp')

    def task(s,core):
        r=fit['trials'][SEEDS.index(s)]
        assert r['seed']==s and r['core']==core
        for k in ['base','cal']:
            assert digest(OUT/f'{s}.{k}')==data['seeds'][str(s)][k]
        assert digest(OUT/f'{s}.n.128')==r['short']['sha'] and digest(OUT/f'{s}.w.512')==r['wide']['sha']
        t=calibrate(core,s,f'{s}.n.128',f'{s}.w.512',str(s))
        print('calibrated',s,t['fixed'],flush=True)
        return dict(seed=s,**t)

    trials=parallel(task,SEEDS)
    verify(src)
    save('gates',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
