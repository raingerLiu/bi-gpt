"""Direction-specific byte patterns. Only the forward direction is used for fitting."""
from common19 import *
import re

TOKEN=rb'[A-Z][a-z]{1,24}'
LINK=rb'(?:(?:of|and|for|the|on|in|to|with|at|by) ){0,2}'
FORWARD=re.compile(rb' \(([A-Z]{3,6})\)')
REVERSE=re.compile(rb'(?<![A-Za-z0-9])([A-Z]{3,6}) \(')
LEFT={n:re.compile(rb'(?<![A-Za-z0-9])('+TOKEN+(b' '+LINK+TOKEN)*(n-1)+rb')\Z') for n in range(3,7)}
RIGHT={n:re.compile(rb'('+TOKEN+(b' '+LINK+TOKEN)*(n-1)+rb')\)') for n in range(3,7)}


class Exclude:
    def __init__(self):
        self.words=set()
        self.names=set()
        self.spans=set()
        for f in BANKS:
            for row in map(json.loads,f.read_text().splitlines()):
                q=row['q'].lower().encode('utf8')
                self.spans.update(q[j:j+16] for j in range(len(q)-15))
                self.words.update(re.findall(rb'[a-z]+',q))
                for name in row['answers']+[row.get(k,'') for k in ('entity','capital','continent')]:
                    if name:
                        raw=name.lower().encode()
                        self.names.add(raw)
                        self.words.add(raw)

    def banned(self,key,name,span):
        v=name.lower()
        if key.lower() in self.words or v in self.names:return True
        if any(t in self.names for t in v.split()):return True
        if any(x in self.names for j in range(2,len(v.split())+1)
               for x in [b' '.join(v.split()[i:i+j]) for i in range(len(v.split())-j+1)]):return True
        x=span.lower()
        return any(x[j:j+16] in self.spans for j in range(len(x)-15))


def parse(doc,reverse,exclude,counters):
    for match in (REVERSE if reverse else FORWARD).finditer(doc):
        k=match[1]
        counters['parentheses']+=1
        if reverse:
            lo=match.start()
            name=RIGHT[len(k)].match(doc,match.end())
            if not name:continue
            hi=name.end()
        else:
            left=doc[max(0,match.start()-61):match.start()]
            name=LEFT[len(k)].search(left)
            if not name:continue
            lo=match.start()-len(name[1])
            hi=match.end()
        v=name[1]
        if len(v)>59 or bytes(t[0] for t in v.split() if 65<=t[0]<=90)!=k:continue
        counters['aligned']+=1
        if exclude.banned(k,v,doc[lo:hi]):
            counters['excluded']+=1
            continue
        counters['accepted']+=1
        yield k.decode(),v.decode(),lo,hi


def mode(rows):
    index=defaultdict(Counter)
    for key,name,*_ in rows:index[key][name]+=1
    result=[]
    for key,counts in sorted(index.items()):
        v=min(counts,key=lambda k:(-counts[k],k))
        result.append([key,v,counts[v],len(counts),sum(counts.values())])
    return result


def main():
    os.umask(0o077)
    TMP.mkdir(exist_ok=True,mode=0o700)
    RES.mkdir(exist_ok=True)
    start=cpu()
    src=hashes(HERE/'extract.py',A14/'results/data.json',*BANKS)
    exclude=Exclude()
    learn={}
    for s in SEEDS:
        p=OLD/f'{s}.64.base'
        assert digest(p)==read(A14/'results/data.json')['pools'][str(s)]['levels']['64']['base']
        rows=[]
        counts=Counter()
        for i,d in enumerate(dociter(p)):
            seen=set()
            for k,v,a,b in parse(d,False,exclude,counts):
                if (k,v) in seen:continue
                seen.add((k,v))
                rows.append([k,v,i,a,b,sha256(d).hexdigest()])
        values=mode(rows)
        print(s,counts,len(rows),len(values),sum(r[3]>1 for r in values),flush=True)
        learn[str(s)]=dict(values=values,rows=rows,counts=counts)
    verify(src)
    put('train',dict(sources=src,sha=store('train',learn),stats={k:dict(v['counts'],votes=len(v['rows']),
         keys=len(v['values']),ambiguous=sum(t[3]>1 for t in v['values'])) for k,v in learn.items()},cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
