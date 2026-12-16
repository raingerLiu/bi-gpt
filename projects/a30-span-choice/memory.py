from lab30 import *
import re
from itertools import groupby
from operator import itemgetter
WORD=re.compile(rb'[A-Za-z]+')
ROW=struct.Struct('<24s21sIIIi')
def make():
    slices=manifest()['base']
    joint=defaultdict(Counter)
    first={}
    total=0
    targets=Counter()
    # Count at most one event per original source, cue and case-folded target.
    with (D/'base').open('rb') as f:
        for source,parts in groupby(slices,key=itemgetter(0)):
            seen=set()
            for s,d,x,n in parts:
                buf=f.read(n)
                assert len(buf)==n and f.read(8)==SEP and s==source
                key=None
                for m in WORD.finditer(buf):
                    i,j=m.span()
                    if key and i-start<64 and buf[i-1]==32 and 3<=j-i<=20 and j<n and (32<=buf[j]<=126 or buf[j]==10):
                        name=m[0].lower()
                        if key!=name and (key,name) not in seen:
                            seen.add((key,name))
                            joint[key][name]+=1
                            targets[name]+=1
                            total+=1
                            first.setdefault((key,name),buf[i:j+1])
                    if i and 3<=j-i<=24 and m[0][:1].isupper():
                        start=i
                        key=m[0].lower()
        assert f.read()==b''
    result={'main':{},'frequency':{}}
    groups=defaultdict(list)
    log=lambda x:x.bit_length()-1
    for k in sorted(joint):
        a=sum(joint[k].values())
        options=[]
        for y,c in joint[k].items():
            if c<2:continue
            b=targets[y]
            lift=log(c)+log(total)-log(a)-log(b)
            options.append((-(c-1)*max(0,lift),-c,y,b,lift))
        if not options:continue
        for mode,selected in [('main',min(options)),('frequency',min(options,key=lambda t:(t[1],t[2])))]:
            score,neg,y,b,lift=selected
            if mode=='main' and score==0:continue
            result[mode][k]=(first[k,y],a,b,-neg,lift)
            if mode=='main':groups[log(a),log(-neg)].append(k)
    result['wrong']={}
    matches=0
    for order in groups.values():
        order.sort(key=lambda x:hashlib.sha256(x).digest())
        for k,j in zip(order,order[1:]+order[:1]):
            text=result['main'][j][0]
            matches+=text==result['main'][k][0]
            result['wrong'][k]=(text,*result['main'][k][1:])
    keys=sorted(result['frequency'])
    info={}
    for mode,d in result.items():
        path=W30/(mode+'.bin')
        with path.open('wb') as f:
            for k in keys:f.write(ROW.pack(k,*d.get(k,(b'',0,0,0,0))))
        info[mode]=dict(entries=len(d),sha=digest(path),size=path.stat().st_size)
    return dict(total=total,cues=len(joint),distinct=len(first),eligible=len(keys),unchanged=matches,models=info)
def main():
    t=cpu()
    src=src30(P30/'memory.py',P30/'RULES.md',R/'segments.gz',R/'data.json')
    check('data','base')
    begin=cpu()
    stats=make()
    used=cpu()-begin
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<6*1024**2
    verify(src)
    write30('memory',dict(sources=src,**stats,build_ns=used,cpu_ns=cpu()-t,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(stats)
if __name__=='__main__':main()
