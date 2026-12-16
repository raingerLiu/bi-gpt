from kit import *
import numpy as np,gzip,re
from tempfile import TemporaryDirectory
sys.path.insert(0,str(P))
from questions import prompt,questions,BANKS
WORD=re.compile(rb'(?<=[^A-Za-z])[A-Za-z]{3,}(?=[^A-Za-z])')


def support_in(raw,words,qs):
    result=[]
    for word,q in zip(words,qs):
        target=q['answers'][0].lower().encode()
        city=q['capital'].lower().encode()
        pattern=re.compile(rb'(?<![a-z])'+re.escape(target)+rb'(?![a-z])')
        anchor=re.compile(rb'(?<![a-z])'+re.escape(city)+rb'(?![a-z])')
        n=near=selected=0
        start=0
        while (i:=raw.find(target,start))!=-1:
            start=i+1
            if not pattern.match(raw,i):continue
            n+=1
            p=raw[max(0,i-64):i].split(bytes(1))[-1]
            near+=bool(anchor.search(p))
            match=WORD.findall(p[:-11])
            selected+=bool(match and match[-1]==word)
        result.append([n,near,selected])
    return result


def main():
    st=cpu()
    src=src18(P/'src/intervene.cpp',P/'intervene.py',P/'INTERVENTION.md',R/'qa.json',R/'fit.json',BANKS['diag'])
    build18('intervene')
    qs=[v for v in questions()['reverse'] if v['kind']=='capital']
    words=[max(re.findall(rb'[a-z]+',q['capital'].lower().encode()),key=len) for q in qs]
    assert len(set(words))==44 and all(w in prompt(q).lower() for w,q in zip(words,qs))
    rows=[]
    buf=b''.join(bytes([len(w)])+w for w in words)
    chosen=[]
    for q in qs:
        p=prompt(q)
        y=q['answers'][0].encode()
        buf+=bytes([len(p),len(y)])+p+y
        cues=[]
        for j in range(len(y)):
            c=WORD.findall((p+y[:j])[-64:-11])
            cues.append(c[-1].lower().decode() if c else '')
        chosen.append(cues)
    print('selected',sum(w.decode() in v for w,v in zip(words,chosen)),chosen[0])
    def key(w):
        if not w:return 0
        h=1
        for x in w.encode()[::-1]:h=((h*33)&0xffffffff)^x
        return h|1
    with TemporaryDirectory(dir=OUT18) as d:
        path=Path(d)/'in'
        path.write_bytes(buf)
        for s in SEEDS:
            check17(s,get17('fit')['trials'][s-900])
            dest=Path(d)/'out'
            f=OUT18/f'{s}.pack'
            assert digest(f)==read18('fit')['trials'][str(s)]['sha']
            run(13,OUT18/'intervene',*base17(s),f,path,dest)
            arr=np.fromfile(dest,dtype=[('cue','<u4'),('v','<u2',(8,45))])
            assert arr['cue'].tolist()==[key(x) for v in chosen for x in v]
            assert (arr['v']>0).all()
            at=0
            costs=[]
            for v in chosen:
                a=arr['v'][at:at+len(v)]
                costs.append((16-np.log2(a.astype(float))).sum(axis=(0,1))/len(v))
                at+=len(v)
            table=np.array(costs)
            diag=table[:,:44].diagonal()
            gap=(table[:,:44].sum(1)-diag)/43-diag
            draws=np.random.default_rng(180019)
            order=np.argsort(draws.random((10000,44)),axis=1)
            null=table[np.arange(44),order].mean(1)
            support=support_in(inputs(s)[0].read_bytes().lower(),words,qs)
            rows.append(dict(seed=s,matrix=table.tolist(),gap=float(gap.mean()),wins=int((gap>0).sum()),
                       top=int((diag<table[:,:44]+np.eye(44)).all(1).sum()),p=float((1+(null<=diag.mean()).sum())/10001),
                       support=support))
            print(s,rows[-1]['gap'],rows[-1]['p'],rows[-1]['top'],np.sum(support,0),flush=True)
    verify(src)
    save18('intervention',dict(sources=src,words=[w.decode() for w in words],ids=[q['id'] for q in qs],
                    chosen=chosen,trials=rows,cpu_ns=cpu()-st))


if __name__=='__main__':
    main()
