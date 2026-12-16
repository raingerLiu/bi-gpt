from common import *
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import re,math

MODES={'long':(4096,3),'big':(8192,1),'small':(4096,1),'local':(4096,0),'table':(4096,2)}
STATES=[0xD459A721,150001,150002,150003,150004]
N=10**7


def task(core,arm,state):
    c,m=MODES[arm]
    with TemporaryDirectory(dir=OUT) as d:
        p=Path(d)/'prompt'
        p.write_bytes(inputs(900)[0].read_bytes()[:32])
        o=Path(d)/'raw'
        args=[OLD/f'900.64.{c}.{ext}' for ext in ['tree','gate']]
        log=run(core,'./sample',*args,p,N,o,OUT/'900.long',state,m)
        raw=o.read_bytes()
        assert raw.decode().encode()==raw and len(raw)==N
        if arm in ('long','big') and state==STATES[0]:
            assert digest(o)==load('bench')['models'][arm]['runs'][0]['sha']
        runs=[(r.end()-r.start(),r.start(),r[0][0]) for r in re.finditer(rb'(.)\1{31,}',raw,re.S)]
        spans=sorted(runs,reverse=True)
        longest,begin,value=spans[0] if spans else (0,None,None)
        if not longest:
            longest=max(r.end()-r.start() for r in re.finditer(rb'(.)\1+',raw,re.S))
            begin=next(r.start() for r in re.finditer(rb'(.)\1+',raw,re.S) if r.end()-r.start()==longest)
            value=raw[begin]
        result=dict(arm=arm,state=state,sha=digest(o),longest=longest,begin=begin,byte=value,
                    counts=[sum(n>=k for n,_,_ in runs) for k in (32,128,512,1000)],
                    top=spans[:8],forced=int(log.split()[1]))
        if state==STATES[0] and arm=='long':
            o.write_bytes(p.read_bytes()+raw[:begin+1])
            lines=run(core,'./trace',OLD/'900.64.4096',OUT/'900.long',o,longest).splitlines()
            trace=[]
            for line in lines:
                fields=list(map(int,line.split()))
                i,x,length,distance,candidate,w=fields[:6]
                assert x==value and len(fields)==38 and i==len(trace)
                probs=[math.prod(fields[k:k+8])/2**128 for k in range(6,38,8)]
                trace.append(dict(run=i+1,length=length,distance=distance,candidate=candidate,
                                  table=w,probs=probs,q=fields[6:]))
            assert len(trace)==longest
            result['trace']=trace
        print(arm,state,longest,value,result['counts'],flush=True)
        return result


def main():
    start=cpu()
    validate(900)
    assert digest(OUT/'900.long')==load('fit')['trials']['900']['long']['sha']['long']
    src=hashes([HERE/'trace.py',HERE/'DIAGNOSTIC.md',HERE/'tests/trace.cpp',HERE/'tests/sample.cpp',
                RES/'bench.json',RES/'fit.json',COMMON/'utf8.hpp'])
    for k in ['sample','trace']:build(k,HERE/f'tests/{k}.cpp')
    jobs=[(a,s) for i,s in enumerate(STATES) for a in list(MODES)[i:]+list(MODES)[:i]]
    def stride(i):
        results=[]
        for a,s in jobs[i::2]:
            results.append(task([1,9][i],a,s))
            (OUT/f'trace-{i}.json').write_text(json.dumps(results))
        return results
    with ThreadPoolExecutor(2) as ex:
        trials=sum(ex.map(stride,[0,1]),[])
    trace=trials[0].pop('trace')
    import gzip
    p=RES/'trace.json.gz'
    p.write_bytes(gzip.compress(json.dumps(trace,separators=(',',':')).encode(),mtime=0))
    verify(src)
    save('trace',dict(sources=src,sha=digest(p),trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
