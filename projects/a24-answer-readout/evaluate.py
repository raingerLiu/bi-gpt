from targets import valid_words
from signal24 import *
from model import MODES
from random import Random

def evaluate():
    lib=Library()
    q,r=inputs('held')
    overlap=set()
    for group in ('train','pilot'):
        for part in inputs(group):
            for seq in part:overlap.update(grams(seq,4))
    predictions=[(D/(k+'.out')).read_bytes().splitlines() for k in MODES]
    cases=[]
    with (D/'held7.win').open() as f:
        for i,(qs,refs,line,*outs) in enumerate(zip(q,shifts(q,r),f,*predictions,strict=True)):
            passages=[words(p) for p,_ in lib.passages(line)]
            windows=[(x,y) for _,(x,y,*_) in lib.passages(line)]
            keys=set(map(stem,qs))
            pool={w for p in passages for w in p if stem(w) not in keys and lib.useful(w)}
            clear=not (grams(qs,4)|grams(r[i],4))&overlap
            labels=[valid_words(qs,r[j],passages,lib,k) for k in (4,3) for j in refs]
            votes={}
            for mode,out in zip(MODES,outs):
                ns,size,n,*rest=out.split()
                n=int(n)
                assert int(size)==len(pool) and n==min(5,len(pool)) and len(rest)==3*n
                positions=list(map(int,rest[:2*n:2]))
                answers=rest[2*n:]
                assert len(set(a.lower() for a in answers))==n
                for a,x in zip(answers,positions):
                    y=x+len(a)
                    assert a.lower() in pool and any(l<=x<y<=b for l,b in windows)
                    assert a==lib.mem[x:y] and not lib.mem[y:y+1].isalnum()
                    assert x==0 or not lib.mem[x-1:x].isalnum()
                ranking=[next((j+1 for j,a in enumerate(answers) if a.lower() in goal),0) for goal in labels]
                votes[mode]=dict(positions=positions,ranks=ranking)
            cases.append(dict(id=i,clear=clear,size=len(pool),possible=[int(bool(y)) for y in labels],votes=votes))
    return cases

def vec(case,mode,k,limit):
    start=0 if k==4 else 10
    v=case['possible'] if mode=='any' else case['votes'][mode]['ranks']
    truth=int(0<v[start]<=limit)
    wrong=sum(0<x<=limit for x in v[start+1:start+10])
    return [truth,wrong,9*truth-wrong]

def totals(rows):
    return {m:[list(map(sum,zip(*(vec(c,m,k,n) for c in rows)))) for k in (4,3) for n in (1,5)]
            for m in MODES+['any']}

def boot(rows):
    rng=Random(2404)
    cols={m:[] for m in MODES[1:]}
    n=len(rows)
    for c in rows:
        a=vec(c,'full',4,1)[2]
        for m in cols:cols[m].append(a-vec(c,m,4,1)[2])
    runs={m:[] for m in cols}
    for _ in range(10000):
        idx=rng.choices(range(n),k=n)
        for m in cols:runs[m].append(sum(map(cols[m].__getitem__,idx)))
    answer={}
    for m,values in runs.items():
        values.sort()
        answer[m]=[sum(cols[m]),values[249],values[9749]]
    return answer

def main():
    t=cpu()
    src=hashes(P/'evaluate.py',R/'model.json',P/'signal24.py',P/'targets.py',P/'model.py')
    model=fetch('model')
    pin('model',*model['files'])
    pin('held_frozen','held7.win')
    pin('split','index','library','library.map',*(k+'.'+z for k in SETS for z in ['q','r']))
    rows=evaluate()
    assert len(rows)==3458
    file=R/'cases.gz'
    file.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    clear=[c for c in rows if c['clear']]
    print(len(clear),totals(rows),totals(clear),flush=True)
    diff=boot(rows)
    print(diff)
    verify(src)
    write('scores',dict(sources=src,sha=digest(file),n=len(rows),clear=len(clear),all_scores=totals(rows),
                        clear_scores=totals(clear),paired=diff,cpu_ns=cpu()-t))
if __name__=='__main__':main()
