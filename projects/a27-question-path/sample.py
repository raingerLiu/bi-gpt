from lib27 import *
import re
# Match a single variable with ordinary English words to its right, retaining raw offsets.
start=re.compile(rb' ([A-Z][a-z]{2,19})(?= )')
token=re.compile(rb'[A-Za-z]{1,20}(?=[^A-Za-z]|$)')

def make():
    info=manifest()
    extra=json.loads(gzip.decompress((RES/'extra.gz').read_bytes()))
    skip={r[0] for entries in [*info.values(),extra] for r in entries}
    index=list(struct.iter_unpack('<III',gzip.decompress(MAP.read_bytes())))
    order=sorted({s for s,_,_ in index}-skip,key=lambda s:hashlib.sha256(f'a25.{s}'.encode()).digest())
    keep=set(order[:16384])
    pos=0
    pool=defaultdict(list)
    n=0
    # Stream in A21 order; each side is contiguous and never crosses a segment.
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as stream:
        for d,(s,a,b) in enumerate(index):
            orig=pos
            pos+=b-a+8
            if s not in keep:continue
            buf=stream[orig:orig+b-a]
            for hit in start.finditer(buf):
                left=hit.end()
                j=left
                while j-left<40 and buf[j:j+1]==b' ':
                    m=token.match(buf,j+1)
                    if not m:break
                    j=m.end()
                    size=m.start()-left
                    if size<11 or len(m[0])<3 or hit[1].lower()==m[0].lower():continue
                    key=buf[left:m.start()]
                    pool[key].append((s,d,orig,hit.start(),left,m.start(),j))
                    n+=1
        used=set()
        cases=[]
        for phrase in sorted((k for k,v in pool.items() if len(v)>1),key=lambda s:(-len(s),hashlib.sha256(s).digest())):
            group=pool[phrase]
            found=False
            for i,a in enumerate(group):
                if a[0] in used:continue
                p=a[2]
                for b in group[i+1:]:
                    if b[0] in used or a[0]==b[0]:continue
                    q=b[2]
                    if stream[p+a[3]:p+a[4]]==stream[q+b[3]:q+b[4]]:continue
                    if stream[p+a[5]:p+a[6]].lower()==stream[q+b[5]:q+b[6]].lower():continue
                    cases.append([a,b])
                    used.update([a[0],b[0]])
                    found=True
                    break
                if found:break
    return cases,n,len(pool),len(skip)

def natural(cases,longer=False):
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as stream:
        for a,b in cases:
            prompts=[]
            answers=[]
            for s,d,orig,x,y,j,k in (a,b):
                prompts.append(stream[orig+(max(0,j-128) if longer else x):orig+j])
                answers.append(stream[orig+j:orig+k])
            assert prompts[0][-11:]==prompts[1][-11:] and answers[0].lower()!=answers[1].lower()
            yield prompts+answers

def main():
    t=cpu()
    src=sources(P27/'sample.py',MAP,R/'segments.gz',RES/'extra.gz',RES/'setup.json',R/'data.json')
    assert digest(DATA)==TRAIN_SHA and digest(RES/'extra.gz')==get('setup')['sha']
    cases,n,unique,skip=make()
    sha=zipped('pairs',cases)
    info=Counter(a[5]-a[4] for a,b in cases)
    assert min(info)>=11 and max(info)<=40 and all(a[5]-a[4]==b[5]-b[4] for a,b in cases)
    verify(src)
    save27('sample',dict(sources=src,skip=skip,source_count=16384,raw=n,unique=unique,pairs=len(cases),
         sha=sha,train=TRAIN_SHA,lengths=info,cpu_ns=cpu()-t))
    print(n,unique,len(cases),info)
if __name__=='__main__':main()
