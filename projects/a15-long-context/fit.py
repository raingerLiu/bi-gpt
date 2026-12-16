from concurrent.futures import ThreadPoolExecutor
from common import *


def main():
    start=cpu()
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['freeze']
    src=hashes([HERE/'PLAN.md',HERE/'common.py',HERE/'fit.py',HERE/'src/long.hpp',HERE/'src/learn.cpp',
                A14/'results/fit.json',A14/'results/data.json',A11/'src/memory.hpp',A08/'src/model.hpp',
                COMMON/'tree.hpp',COMMON/'common.hpp'])
    trials={}
    if not pilot:
        prev=load('pilot-fit')
        assert prev['sources']==src
        assert load('pilot')['advance']
        trials=prev['trials']
        validate(900)
        for d in trials['900'].values():
            for k,h in d['sha'].items():
                assert digest(OUT/('900.'+('long.' if k in ['null','wrong'] else '')+k))==h
        src.update(hashes([RES/'pilot-fit.json',RES/'pilot.json']))
    build('learn')
    for s in (SEEDS[:1] if pilot else SEEDS[1:]):
        validate(s)
        with ThreadPoolExecutor(2) as ex:
            trials[str(s)]=dict(zip(WIDTH,ex.map(lambda k:train(1 if k=='long' else 9,s,k),WIDTH)))
        validate(s)
        print(s,trials[str(s)],flush=True)
    verify(src)
    save('pilot-fit' if pilot else 'fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
