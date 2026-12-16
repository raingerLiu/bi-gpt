from lib import *
from concurrent.futures import ThreadPoolExecutor


def main():
    start=cpu()
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['freeze']
    src=src17(THIS/'fit.py',THIS/'src/train.cpp')
    if pilot:trials=[]
    else:
        prev=get17('pilot-fit')
        assert prev['sources']==src and get17('pilot')['advance']
        trials=prev['trials']
        src.update(hashes([LOG/'pilot-fit.json',LOG/'pilot.json']))
    compile17('train')
    def job(s):
        check(s)
        r=fit17(s,1 if s%2==0 else 9)
        check(s)
        print(s,r,flush=True)
        return r
    with ThreadPoolExecutor(2) as ex:
        trials+=list(ex.map(job,SEEDS[:1] if pilot else SEEDS[1:]))
    verify(src)
    put17('pilot-fit' if pilot else 'fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
