from pathlib import Path
import sys
P=Path(__file__).resolve().parent
A19=P.parent/'a19-relations'
sys.path.insert(0,str(A19))
from common19 import *
from extract import Exclude,LINK,TOKEN
import re

RESULT=P/'results'
WORK=ROOT/'.runtime/a20'
WORK.mkdir(exist_ok=True,mode=0o700)
RESULT.mkdir(exist_ok=True)
# Every possible start, all prefixes of 3-6 content words.
START=re.compile(rb'(?<![A-Za-z0-9])(?=([A-Z][a-z]{1,24}(?: '+LINK+TOKEN+rb'){2,5})(?![A-Za-z0-9]))')
BEFORE=re.compile(TOKEN+b' '+LINK+rb'\Z')
AFTER=re.compile(b' '+LINK+TOKEN+rb'(?![A-Za-z0-9])')
CODE=re.compile(rb'(?<![A-Za-z0-9])[A-Z]{3,6}(?![A-Za-z0-9])')
PREFIX=re.compile(rb'[A-Z][a-z]+')


def source20(*paths):
    return hashes(P/'names.py',P/'PILOT.md',A19/'extract.py',RES/'train.json',*BANKS,*paths)


def dump(name,v):
    (RESULT/f'{name}.json').write_text(json.dumps(v,indent=1)+'\n')


def get20(name):
    return read(RESULT/f'{name}.json')


def allnames(doc,exclude):
    codes=set(CODE.findall(doc))
    rows={}
    for m in START.finditer(doc):
        i=m.start()
        left=not BEFORE.search(doc[max(i-48,0):i])
        k=b''
        for t in PREFIX.finditer(m[1]):
            k+=t[0][:1]
            if len(k)<3:continue
            j=i+t.end()
            name=doc[i:j]
            if len(name)>59 or exclude.banned(k,name,name):continue
            full=left and not AFTER.match(doc,j)
            key=(k.decode(),name.decode())
            if key not in rows or full and not rows[key][1]:
                rows[key]=(i,int(full),int(k in codes))
    return rows


def train_names(s):
    start=cpu()
    exclude=Exclude()
    p=OLD/f'{s}.64.base'
    assert digest(p)==read(A14/'results/data.json')['pools'][str(s)]['levels']['64']['base']
    values=defaultdict(lambda:defaultdict(list))
    for i,d in enumerate(dociter(p)):
        for (k,v),(a,full,code) in allnames(d,exclude).items():
            values[k][v].append([i,a,full,code])
    out=WORK/f'{s}.names'
    out.write_bytes(gzip.compress(json.dumps(values,separators=(',',':')).encode(),compresslevel=3,mtime=0))
    counts=dict(seed=s,keys=len(values),names=sum(map(len,values.values())),rows=sum(len(lst)
        for v in values.values() for lst in v.values()),sha=digest(out),cpu_ns=cpu()-start)
    print(counts,flush=True)
    return values,counts


def main():
    start=cpu()
    src=source20(RES/'data.json',A14/'results/data.json')
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['rest']
    seeds=SEEDS[:1] if pilot else SEEDS[1:]
    trials=[]
    for s in seeds:
        values,t=train_names(s)
        if pilot:
            a=unstore('train',load('train')['sha'])[str(s)]
            keys=set(r[0] for r in a['values'])
            records=unstore('evidence',load('data')['sha'])
            c=Counter()
            for k,v,r,*_ in records:
                if not r or k in keys:continue
                c['missing']+=1
                if k not in values:continue
                c['any']+=1
                vs=values[k]
                if v not in vs:continue
                c['found']+=1
                c['alone']+=not any(t[-1] for t in vs[v])
                c['many']+=len(vs)>1
                c['freq']+=v==min(vs,key=lambda x:(-len(vs[x]),x))
            print(c,flush=True)
            t['pilot']=c
        trials.append(t)
    verify(src)
    dump('pilot' if pilot else 'rest',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
