"""Replay integer learning and held predictions from the frozen library and passages."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from signal24 import *
from targets import valid_words
from model import MODES

MASK=(1<<18)-1

def feature(g,x,y=0,z=0):
    h=(g<<24)|(x<<16)|(y<<8)|z
    h=h*1025&0xffffffff
    h^=h>>6
    h=h*9&0xffffffff
    h^=h>>11
    h=h*32769&0xffffffff
    return (h^(h>>16))&MASK

def extract(q,buf,cue,lib):
    ask=[stem(w) for w in cue if 3<=len(w)<=32]
    kind=address(ask[0])&255 if ask else 0
    keys=set(map(stem,q))
    query=set(ask)
    groups=defaultdict(list)
    for rank,(raw,(start,_,_,center,_)) in enumerate(buf):
        seq=[(m[0],m[0].lower(),m.start()+start) for m in WORD.finditer(raw) if 3<=len(m[0])<=32]
        marks={pos:stem(w) for _,w,pos in seq if stem(w) in query}
        matches=min(5,len(set(marks.values())))
        for token,w,pos in seq:
            if stem(w) in keys or not lib.useful(w):continue
            closest=min([abs(pos-x) for x in marks]+[999])
            groups[w].append((rank,pos,center,token,closest,matches))
    result={}
    for w,lst in groups.items():
        first,pos,_,raw,_,matches=lst[0]
        doc=len(set(row[0] for row in lst))
        _,u,c,*_=min(lst,key=lambda row:abs(row[1]-row[2]))
        gap=abs(u-c)
        dist=gap//16
        near=min(7,min(row[4] for row in lst)//8)
        cover=max(row[5] for row in lst)
        left=int(u<c)
        length=min(10,len(w))
        count=min(7,len(lst))
        shape=2 if raw[:1].isdigit() else int(raw[:1].isupper())
        freq=lib.freq(w).bit_length()-1
        axes=[(freq,),(doc,),(count,),(first,),(dist,),(shape,),(length,),(left,),
              (freq,doc),(freq,count),(doc,first),(shape,freq//4),(shape,doc),(shape,length),
              (dist,doc),(dist,left),(near,),(cover,),(matches,),(near,cover),(near,shape),(cover,doc),
              (kind,shape),(kind,freq//4),(kind,near),(kind,doc),(kind,left),(kind,length)]
        f=tuple(feature(i,*v) for i,v in enumerate(axes,1))
        rule=(doc<<32)+(len(lst)<<20)+((256-gap)<<8)+(31-freq)
        result[w]=(f,pos,rule)
    return result

def retrain(lib):
    q,r=inputs('train')
    pairs=shifts(q,r)
    modes=MODES[:3]
    rows={k:[] for k in modes}
    labels=iter((D/'targets').read_bytes().splitlines())
    with (D/'train7.win').open() as source:
        for qs,line,ids in zip(q,source,pairs,strict=True):
            y=[]
            passages=list(lib.passages(line))
            text=[words(x[0]) for x in passages]
            for u in ids[:2]:
                count,*ref=next(labels).split()
                assert len(ref)==int(count)
                gold=valid_words(qs,r[u],text,lib)
                assert set(ref)==gold
                y.append(gold)
            if not any(y):continue
            pool=extract(qs,passages,qs,lib)
            for m in modes:
                gold=y[m=='shuffle']
                if not gold or len(gold)==len(pool):continue
                l=[[],[]]
                for w in sorted(pool):
                    a=pool[w][0]
                    l[w in gold].append(a[:16] if m=='blind' else a)
                rows[m].append(l)
    assert next(labels,None) is None
    answers={}
    models={}
    for m in modes:
        w=[0]*(MASK+1)
        tally=[0]*len(w)
        last=[0]*len(w)
        step=updates=0
        def value(keys):return sum(map(w.__getitem__,keys))
        for _ in range(4):
            for neg,pos in rows[m]:
                a=max(pos,key=value)
                b=max(neg,key=value)
                if value(a)-value(b)<8:
                    updates+=1
                    for f,change in [(a,1),(b,-1)]:
                        for k in f:
                            tally[k]+=(step-last[k])*w[k]
                            last[k]=step
                            w[k]+=change
                step+=1
        for k in range(len(tally)):tally[k]+=(step-last[k])*w[k]
        assert (D/(m+'.bin')).read_bytes()==array('q',tally).tobytes()
        models[m]=tally
        answers[m]=[len(rows[m]),updates,len(tally),sum(z!=0 for z in tally)]
        print(m,answers[m],flush=True)
    return models,answers

def main():
    t=cpu()
    pin('model',*fetch('model')['files'])
    lib=Library()
    models,train=retrain(lib)
    queries=[words(s) for s in (D/'held.q').read_bytes().split(b'\n')[:-1]]
    outputs={k:(D/(k+'.out')).read_bytes().splitlines() for k in MODES}
    checks=Counter()
    with (D/'held7.win').open() as f:
        for i,(qs,line) in enumerate(zip(queries,f,strict=True)):
            if i%17:continue
            passages=list(lib.passages(line))
            pool=extract(qs,passages,qs,lib)
            for mode in MODES:
                top=[]
                if mode=='wrong':pool=extract(qs,passages,queries[(i+1)%len(queries)],lib)
                for feat,offset,rule in pool.values():
                    if mode=='blind':feat=feat[:16]
                    score=rule if mode=='static' else sum(map(models['full' if mode=='wrong' else mode].__getitem__,feat))
                    top.append((-score,offset))
                ns,n,k,*rest=outputs[mode][i].split()
                assert len(pool)==int(n)
                ref=list(map(int,rest[:2*int(k)]))
                assert ref==[x for score,p in sorted(top)[:5] for x in (p,-score)]
                checks[mode]+=1
    write('retrain',dict(sources=hashes(Path(__file__).resolve(),R/'model.json',P/'targets.py',P/'signal24.py'),
                         train=train,checks=checks,cpu_ns=cpu()-t))
if __name__=='__main__':main()
