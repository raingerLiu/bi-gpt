"""Replay seed 900 from frozen streams, while holding the A16 checkpoint fixed."""
from kit import *
from tempfile import TemporaryDirectory


def main():
    start=cpu()
    src=src18(P/'retrain.py',P/'src/pack.cpp',R/'pilot-fit.json',LOG/'pilot-fit.json',RESULT/'sampling.json')
    trial=get17('pilot-fit')['trials'][0]
    check17(900,trial)
    compile17('train')
    build18('pack')
    with TemporaryDirectory(dir=OUT18) as tmp:
        d=Path(tmp)
        trained=fit17(900,23,folder=d)
        assert trained['nets']==trial['nets']
        packed=pack(900,23,d,d)
        assert packed['sha']==read18('pilot-fit')['trials']['900']['sha']
    check17(900,trial)
    verify(src)
    base_s=get('sampling')['train_s']
    print(base_s,trained,packed,flush=True)
    save18('retrain',dict(sources=src,seed=900,core=23,base_s=base_s,fit=trained,pack=packed,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
