from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from statistics import median
from support import *
from bench import diversity
from trace import STATES,N

FRESH=list(range(160001,160006))


def sample(core,prompt,length,state,use,target,files=None):
    tree,gate,table=files or [*inputs(900)[1:3],OUT/'900.long']
    ns,forced=map(int,run(core,DIR/'generate',tree,gate,prompt,length,target,table,state,int(use)).split())
    data=target.read_bytes()
    assert len(data)==length and data.decode().encode()==data
    return data,dict(state=state,use=use,ns=ns,forced=forced,sha=digest(target))


def main():
    start=cpu()
    check(900)
    src=sources(NODE/'sampling.py',NODE/'src/generate.cpp',A15/'bench.py',A15/'trace.py',COMMON/'utf8.hpp')
    compile_node('generate')
    def one(core,state,use,bench=False):
        with TemporaryDirectory(dir=DIR) as tmp:
            p=Path(tmp)/'prompt'
            o=Path(tmp)/'output'
            with inputs(900)[0].open('rb') as f:p.write_bytes(f.read(32))
            logs=[]
            if bench: sample(core,p,32768,state,use,o)
            for _ in range(3 if bench else 1):
                data,log=sample(core,p,N,state,use,o)
                logs.append(log)
            assert len({r['sha'] for r in logs})==1
            stats=diversity(data)
            print(core,hex(state),use,stats['longest'],min(stats['unique8']),[v['ns'] for v in logs],flush=True)
            return dict(state=state,use=use,logs=logs,diversity=stats)
    major=one(23,STATES[0],True,True)
    us=median(t['ns'] for t in major['logs'])/1e10
    train_s=load('bench')['models']['long']['train_s']
    known_s=train_s+10*us
    jobs=[(s,True) for s in STATES[1:]]+[(s,u) for i,s in enumerate(FRESH) for u in ([True,False] if i%2 else [False,True])]
    def work(i):
        return [one((1,9)[i],s,u) for s,u in jobs[i::2]]
    with ThreadPoolExecutor(2) as ex:trials=[major]+sum(ex.map(work,[0,1]),[])
    check(900)
    verify(src)
    passed=us<=4.24 and known_s<=36900 and all(d['diversity']['ok'] for d in trials if d['use'])
    put('sampling',dict(sources=src,us=us,n=N,train_s=train_s,known_s=known_s,ratio=369000000/known_s,
                        trials=trials,passed=passed,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
