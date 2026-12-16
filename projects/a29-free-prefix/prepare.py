from kit29 import *
import sample
def putinput(key,seq):
    with (W29/key).open('wb') as f:
        for v in seq:
            assert 0<len(v)<256 and bytes(1) not in v
            f.write(bytes([len(v)])+v)
    return digest(W29/key)

def main():
    t=cpu()
    src=sources29(P29/'prepare.py',A27/'sample.py',R28/'fresh.json',R28/'segments.gz',MAP,R/'segments.gz',RES/'extra.gz',*PATHS)
    assert digest(DATA)==TRAIN_SHA and digest(RES/'extra.gz')==get('setup')['sha']
    v=read28('fresh')
    assert v['edge']+32768+2048==79707
    index=list(struct.iter_unpack('<III',gzip.decompress(MAP.read_bytes())))
    order=sorted({s for s,_,_ in index},key=lambda s:hashlib.sha256(f'a25.{s}'.encode()).digest())
    current=set(order[79707:145243])
    additional=order[145243:153435]
    blocks=set(additional)
    assert len(current)==65536 and not blocks&current
    script=(A27/'sample.py').read_text()
    assert script.count('keep=set(order[:16384])')==1
    env={'__name__':'replay','selection':current}
    exec(compile(script.replace('keep=set(order[:16384])','keep=selection'),str(A27/'sample.py'),'exec'),env)
    cases,raw,unique,_=env['make']()
    assert len({s for row in cases for s,*_ in row})==len(cases)*2
    assert {s for row in cases for s,*_ in row}<=current
    offsets=defaultdict(list)
    cursor=0
    for d,(s,x,y) in enumerate(index):
        if s in blocks:offsets[s].append((d,cursor,y-x))
        cursor+=y-x+8
    body=[]
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mem:
        for s in additional:
            choices=[]
            for d,x,n in offsets[s]:
                choices.extend((s,d,x,i) for i in range(1,n-3) if mem[x+i]&192!=128)
            if choices:
                pos=int.from_bytes(hashlib.sha256(f'a29.{s}'.encode()).digest(),'big')%len(choices)
                body.append(choices[pos])
        bodyhash=putinput('body',(mem[x+max(0,i-128):x+i] for s,d,x,i in body))
    inputs={'body':bodyhash,'natural':putinput('natural',(v for row in natural(cases) for v in row[:2])),
            'qa':putinput('qa',(prompt(q) for qs in bank().values() for q in qs))}
    lengths=Counter(a[5]-a[4] for a,b in cases)
    data=dict(n=len(cases),long=sum(v for k,v in lengths.items() if k>=21),body=len(body),lengths=lengths)
    print(data,flush=True)
    verify(src)
    write29('data',dict(**data,inputs=inputs,sources=src,sha=archive('sources',dict(cases=cases,body=body)),
           raw=raw,unique=unique,train=TRAIN_SHA,cpu_ns=cpu()-t))
if __name__=='__main__':main()
