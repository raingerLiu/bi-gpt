"""Post-freeze scoring. No response is available to the retriever."""
from common import *
from array import array
sys.path.insert(0,str(A22/'tests'))
from replay import address

def stem(w):
    return w[:-1] if len(w)>4 and w.endswith(b's') and not w.endswith(b'ss') else w

def grams(w,k):
    return set(zip(*(w[j:] for j in range(k))))

def grouping(q,r):
    groups=defaultdict(list)
    for i,line in enumerate(q):groups[line[0]].append(i)
    blocks=[]
    for group in groups.values():
        group.sort(key=lambda i:len(r[i]))
        parts=[group[j:j+32] for j in range(0,len(group),32)]
        if len(parts)>1 and len(parts[-1])<10:parts[-2].extend(parts.pop())
        for block in parts:
            assert len(block)>=10
            block.sort(key=lambda i:sha256(f'2403:{i}'.encode()).digest())
            blocks.append(block)
    return blocks

def shifts(q,r):
    out=[list(range(len(q))) for _ in range(10)]
    for block in grouping(q,r):
        for h,perm in enumerate(out):
            for i,j in zip(block,block[h:]+block[:h]):perm[i]=j
    return list(zip(*out))

def inputs(group):
    raw=[(D/(group+'.'+s)).read_bytes().split(b'\n')[:-1] for s in ('q','r')]
    return [[words(x) for x in arr] for arr in raw]

class Library:
    def __init__(self):
        assert array('I').itemsize==4 and sys.byteorder=='little'
        self.seg=list(struct.iter_unpack('<II',(D/'library.map').read_bytes()))
        with (D/'index').open('rb') as f:
            _,size,n,self.count=struct.unpack('<4I',f.read(16))
            assert n==len(self.seg)+1
            self.starts=array('I')
            self.starts.fromfile(f,n)
            self.head=array('I')
            self.head.fromfile(f,2**22+1)
        with (D/'library').open('rb') as f:self.mem=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        assert len(self.mem)==size
    def freq(self,w):
        k=address(stem(w))
        return self.head[k+1]-self.head[k]
    def useful(self,w):
        return 3<=len(w)<=32 and 0<self.freq(w)<=self.count>>12
    def passages(self,line):
        _,_,n,*v=map(int,line.split())
        assert n<=8 and len(v)==n*5
        seen=set()
        for j in range(0,n*5,5):
            x,y,d,c,score=v[j:j+5]
            s=self.seg[d][0]
            assert s not in seen
            seen.add(s)
            assert self.starts[d]<=x<=c<y<=self.starts[d+1]-8 and y-x<=192
            yield self.mem[x:y],(x,y,d,c,score)

def solve(lib,q,r,bits):
    pairs=shifts(q,r)
    content=[{w for w in a if lib.useful(w)} for a in r]
    rg=[[grams(a,k) for k in (3,4)] for a in r]
    lines=(D/f'pilot{bits}.win').read_text().splitlines()
    tally=[[[0]*10 for _ in range(3)] for _ in range(2)]
    counters=Counter()
    raw=0
    for i,(qs,idx,line) in enumerate(zip(q,pairs,lines,strict=True)):
        keys=set(map(stem,qs))
        targets=[{w for w in content[z] if stem(w) not in keys} for z in idx]
        counters['has_targets']+=bool(targets[0])
        qg=[grams(qs,k) for k in (3,4)]
        rank=[[9]*10 for _ in range(2)]
        for pos,(buf,_) in enumerate(lib.passages(line),1):
            w=words(buf)
            found=set(w)
            gs=[grams(w,k) for k in (3,4)]
            ok=[v.isdisjoint(b) for v,b in zip(gs,qg)]
            counters['windows']+=1
            counters['overlap4']+=int(not ok[1] or not gs[1].isdisjoint(rg[i][1]))
            for z,u in enumerate(idx):
                if targets[z].isdisjoint(found):continue
                for k in (0,1):
                    if ok[k] and rank[k][z]==9 and gs[k].isdisjoint(rg[u][k]):rank[k][z]=pos
        counters['no_results']+=pos_is_empty(line)
        for k in (0,1):
            for j,limit in enumerate((1,3,8)):
                for z,v in enumerate(rank[k]):tally[k][j][z]+=v<=limit
    diff=lambda a:9*a[0]-sum(a[1:])
    d=diff(tally[1][2])
    v=tally[1][2]
    passed=d*100>=45*len(q) and 9*v[0]>=2*sum(v[1:]) and diff(tally[0][2])*100>=27*len(q)
    return dict(counts=counters,three=tally[0],four=tally[1],net9=d,passed=passed)

def pos_is_empty(line):return int(line.split()[2])==0

def main():
    t=cpu()
    src=hashes(P/'signal24.py',P/'common.py',R/'pilot_frozen.json',A22/'tests/replay.py')
    pin('pilot_frozen',*[f'pilot{b}.win' for b in (5,7,9)])
    pin('split','pilot.q','pilot.r','library','library.map','index')
    lib=Library()
    q,r=inputs('pilot')
    rows={b:solve(lib,q,r,b) for b in (5,7,9)}
    best=max([v['net9'] for v in rows.values() if v['passed']],default=0)
    selected=min([b for b,v in rows.items() if v['passed'] and (best-v['net9'])*100<=18*len(q)],default=None)
    verify(src)
    write('signal',dict(sources=src,n=len(q),rows=rows,selected=selected,cpu_ns=cpu()-t))
    for b,v in rows.items():print(b,v)
    print('selected',selected)
if __name__=='__main__':main()
