from kit29 import *
from concurrent.futures import ThreadPoolExecutor
from cold import COLD,PREV

def freeze_mode(args):
    m,core=args
    data=read29('data')
    logs={}
    for tag in ['qa','natural','body'] if m!='cold' else ['qa']:
        probs=baseline()
        if m=='cold':
            idx=2
            table=W28/'empty'
            probs=[OUT/'cold'/k for k in ['tree.8192','policy.bin','long.bin','out.pack']]
        else:
            idx=MODES.index(m)
            table=W28/TABLES[idx]
        n=64 if tag=='qa' else 4
        target=W29/(m+'.'+tag+'.out')
        trace=W29/(m+'.'+tag+'.live')
        log=list(map(int,invoke(core,W29/'search',*probs,table,idx,W29/tag,target,trace,n).split()))
        count=log[0]
        assert count==dict(qa=304,body=data['body'],natural=data['n']*2)[tag]
        assert log[-1]<=6*1024**2 and target.stat().st_size==count*(n+32) and trace.stat().st_size==count*1152
        logs[tag]=dict(log=log,sha=digest(target),trace=digest(trace))
    print(m,[x['log'] for x in logs.values()],flush=True)
    return logs

def main():
    start=cpu()
    src=sources29(P29/'freeze.py',P29/'src/beam.hpp',P29/'src/search.cpp',R29/'data.json',R28/'qa.json',RES/'cold.json')
    data=check29('data')
    for tag,h in data['inputs'].items():assert h==digest(W29/tag)
    pinned()
    pin('cold',*get('cold')['files'])
    assert (W28/'empty').stat().st_size==(1<<26)+20 and not any((W28/'empty').read_bytes())
    compile29('search')
    modes=MODES+['cold']
    with ThreadPoolExecutor(4) as pool:
        values=list(pool.map(freeze_mode,zip(modes,[3,7,11,17]*2)))
    pinned()
    verify(src)
    write29('freeze',dict(sources=src,logs=dict(zip(modes,values)),cpu_ns=cpu()-start))
if __name__=='__main__':main()
