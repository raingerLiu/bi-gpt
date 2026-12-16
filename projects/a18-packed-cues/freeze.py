from kit import *


def main():
    start=cpu()
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['freeze']
    key='pilot-fit' if pilot else 'fit'
    src=src18(P/'freeze.py',P/'src/pack.cpp',LOG/f'{key}.json')
    trials={}
    if pilot:
        assert not (WORK/'hold.eval').exists()
    else:
        verify(read18('pilot-fit')['sources'])
        src.update(hashes([R/'pilot-fit.json']))
        trials.update(read18('pilot-fit')['trials'])
    build18('pack')
    for t in get17(key)['trials']:
        s=t['seed']
        check17(s,t)
        if str(s) not in trials:trials[str(s)]=pack(s,5)
        assert digest(OUT18/f'{s}.pack')==trials[str(s)]['sha']
    verify(src)
    save18(key,dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
