from kit import *
from statistics import median
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
sys.path.insert(0,str(A15))
from bench import diversity
STATES=[0xD459A721,*range(150001,150005),*range(160001,160006)]
ARMS18=['base','near','far','joint']
N=10**7


def args(arm,cold=False):
    w=OUT18/'cold'
    files=[w/'tree.4096',w/'gate',w/'900.long'] if cold else base17(900)
    model=(w if cold else OUT18 if arm=='joint' else WORK)/('900.'+('pack' if arm=='joint' else arm))
    return [*files,ARMS18.index(arm),model]


def sample(arm,core,state,primary=False):
    with TemporaryDirectory(dir=OUT18) as w:
        prompt=Path(w)/'prompt'
        target=Path(w)/'out'
        with inputs(900)[0].open('rb') as f:prompt.write_bytes(f.read(32))
        logs=[]
        for n in ([32768,N,N,N] if primary else [N]):
            t,count=map(int,run(core,OUT18/'generate',*args(arm),prompt,n,state,target,'one').split())
            raw=target.read_bytes()
            assert len(raw)==n and raw.decode().encode()==raw
            if n==N:logs.append(dict(sha=digest(target),ns=t,forced=count))
        assert len({v['sha'] for v in logs})==1
        d=diversity(raw)
        print(arm,state,[v['ns'] for v in logs],d['longest'],min(d['unique8']),flush=True)
        return dict(state=state,arm=arm,logs=logs,diversity=d)


def main():
    start=cpu()
    trial=read18('retrain')
    verify(trial['sources'])
    check17(900,trial['fit'])
    assert digest(OUT18/'900.pack')==trial['pack']['sha']
    src=src18(P/'bench18.py',P/'src/generate.cpp',COMMON/'utf8.hpp',A15/'bench.py',R/'retrain.json')
    build18('generate')
    primary=[sample(k,23,STATES[0],True) for k in ['joint','near','far']]
    trials=primary.copy()
    jobs=[(a,s) for i,s in enumerate(STATES[1:]) for a in (['joint','near'] if i%2 else ['near','joint'])]
    def work(i):
        return [sample(a,(1,9)[i],s) for a,s in jobs[i::2]]
    with ThreadPoolExecutor(2) as ex:trials+=sum(ex.map(work,[0,1]),[])
    models={}
    for r in primary:
        k=r['arm']
        us=median(v['ns'] for v in r['logs'])/1e10
        train_s=trial['base_s']+(sum(trial['fit']['ns'])+(trial['pack']['ns'] if k=='joint' else 0))/1e9
        known=train_s+us*10
        runs=[t for t in trials if t['arm']==k]
        models[k]=dict(us=us,train_s=train_s,known_s=known,ratio=369000000/known,
                       n=len(runs),passed=len(runs)==10 and us<=4.24 and known<=36900 and
                       all(t['diversity']['ok'] for t in runs))
    verify(src)
    save18('bench',dict(sources=src,models=models,trials=trials,n=N,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
