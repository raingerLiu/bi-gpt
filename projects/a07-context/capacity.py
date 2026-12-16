"""Post-hoc data-vs-capacity control, never used to tune A07."""
import json, subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from run import HERE, DATA, PREV, OUT, RES, digest, invoke, usage, sources, CORES


def main():
    start=usage()
    matrix=json.loads((RES/'matrix.json').read_text())
    assert sources()==matrix['sources']
    pools=json.loads((PREV/'results/pools.json').read_text())
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I../a06-byte-gates/src','-Isrc','tests/cap.cpp','-o',OUT/'cap'],cwd=HERE,check=True)

    def run(t):
        group=t['group']
        seed=t['seed']
        cap=OUT/f'{seed}.cap'
        ref=OUT/f'{seed}.local'
        data=DATA/f'{group}.eval'
        assert digest(ref)==t['runs']['local']['sha'] and digest(data)==pools['datasets'][group]['sha256']
        pieces=[DATA/f'{s}.train' for s in t['ids']]
        assert all(digest(p)==pools['seeds'][p.stem]['sha256'] for p in pieces)
        ns,*lines=invoke(t['cpu'],'./cap',ref,cap,data,*pieces).splitlines()
        docs=[[int(n),float(v)] for n,v in map(str.split,lines)]
        assert cap.stat().st_size==ref.stat().st_size
        assert [r[0] for r in docs]==[r[0] for r in t['docs']]
        size=sum(r[0] for r in docs)
        score=sum(r[1] for r in docs)/size
        return dict(seed=seed,group=group,ns=int(ns),sha=digest(cap),bytes=cap.stat().st_size,
                    bpb=score,docs=docs,vs_state=sum(r[3] for r in t['docs'])/size-score)

    with ThreadPoolExecutor(len(CORES)) as ex:
        trials=sum(ex.map(lambda cpu:[run(t) for t in matrix['trials'] if t['cpu']==cpu],CORES),[])
    groups={}
    for g in ('even','odd','fresh'):
        sub=[r for r in trials if r['group']==g]
        groups[g]=dict(bpb=mean(r['bpb'] for r in sub),wins=sum(r['vs_state']>0 for r in sub),
                       gain=mean(r['vs_state'] for r in sub))
    result=dict(groups=groups,trials=trials,script=digest(HERE/'capacity.py'),source=digest(HERE/'tests/cap.cpp'),
                matrix=digest(RES/'matrix.json'),cpu_ns=usage()-start)
    (RES/'capacity.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(groups,result['cpu_ns'])


if __name__=='__main__':
    main()
