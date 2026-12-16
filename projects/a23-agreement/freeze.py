from pathlib import Path
import sys
P=Path(__file__).resolve().parent
A22=P.parent/'a22-question-retrieval'
sys.path.insert(0,str(A22))
from common22 import *

R=P/'results'
D=ROOT/'.runtime/a23'


def get(k):
    return read(R/(k+'.json'))


def put(k,v):
    (R/(k+'.json')).write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')


def main():
    start=cpu()
    D.mkdir(exist_ok=True,mode=0o700)
    R.mkdir(exist_ok=True)
    src=hashes(P/'PLAN.md',P/'src/agree.cpp',P/'freeze.py',HERE/'src/index.hpp',HERE/'src/search.hpp',
               RES/'frozen.json',RES/'fit.json')
    info=load('frozen')
    assert digest(DATA)==TRAIN_SHA and digest(WORK/'index')==load('fit')['sha']
    assert digest(WORK/'questions.txt')==info['sha']
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',A22/'src',P/'src/agree.cpp','-o',D/'agree'],check=True)
    timings=[]
    for j in range(3):
        t=list(map(int,run(23,D/'agree',DATA,WORK/'index',WORK/'questions.txt',D/'out').split()))
        lines=iter((D/'out').read_text().splitlines())
        ns=[]
        items=[]
        for _ in info['questions']:
            dt,n,hits=map(int,next(lines).split())
            ns.append(dt)
            ranked=[]
            for i in range(n):
                row=next(lines).split()
                ranked.append([*map(int,row[:9]),row[9]])
            pools=[list(map(int,next(lines).split())) for k in range(2)]
            for k,order in enumerate(pools):
                assert order==sorted(range(n),key=lambda i:-(ranked[i][7]+k*ranked[i][8]))
            items.append(dict(rows=ranked,local=pools[0],agree=pools[1],hits=hits))
        assert not list(lines)
        if not j:ref=items
        else:assert items==ref
        print(t,min(len(x['rows']) for x in items),flush=True)
        timings.append(dict(log=t,ns=ns))
    path=R/'windows.gz'
    path.write_bytes(gzip.compress(json.dumps(ref,separators=(',',':')).encode(),mtime=0))
    verify(src)
    put('frozen',dict(sources=src,times=timings,sha=digest(path),cpu_ns=cpu()-start))


if __name__=='__main__':main()
