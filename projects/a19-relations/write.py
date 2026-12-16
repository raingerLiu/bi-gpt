"""Allocate a private update on the remaining graph, then write errors in reverse."""
from common19 import *
from collections import deque
from random import Random

MASK=0xffffffff
SALTS=(0x67d0273b,0xe31ca6d1,0x2a62446d)


def mix(x):
    x=(x+(x<<10))&MASK
    x^=x>>6
    x=(x+(x<<3))&MASK
    x^=x>>11
    x=(x+(x<<15))&MASK
    x^=x>>16
    x=(x+(x<<7))&MASK
    return x^(x>>13)


def key_id(k):
    code=1
    for c in k.encode():
        assert 65<=c<=90
        code=(code<<5)|(c&31)
    return code


def label(k,v):
    assert 1<=len(v)<=59 and 3<=len(k)<=6
    tag=mix(key_id(k)^0xb795451b)
    return int.from_bytes(struct.pack('<IB59s',tag,len(v),v.encode()),'little')


def slots(key,salt,n):
    mask=(1<<(n-1).bit_length())-1
    x=key_id(key)^salt
    result=[]
    for j,k in enumerate(SALTS):
        v=mix(x^k)
        while v&mask>=n:v=mix((v+0x9e3779b9)&MASK)
        result.append(j*n+(v&mask))
    return tuple(result)


def forward(weights,edge):
    a,b,c=edge
    return weights[a]^weights[b]^weights[c]


def solve_graph(keys):
    width=(45*len(keys)+99)//100
    pending=[]
    for trial in range(64):
        salt=mix(190000+trial)
        edges=[slots(k,salt,width) for k in keys]
        degree=[0]*(width*3)
        index=[0]*(width*3)
        for i,ids in enumerate(edges):
            for x in ids:
                degree[x]+=1
                index[x]^=i
        leaves=deque(x for x,v in enumerate(degree) if v==1)
        schedule=[]
        while leaves:
            x=leaves.popleft()
            if degree[x]!=1:continue
            i=index[x]
            schedule.append((i,x))
            for site in edges[i]:
                degree[site]-=1
                index[site]^=i
                if degree[site]==1:leaves.append(site)
        pending.append(len(keys)-len(schedule))
        if not pending[-1]:
            assert len({i for i,x in schedule})==len(keys)==len({x for i,x in schedule})
            return width,salt,edges,schedule[::-1],pending
    raise RuntimeError(('unresolved graph',pending))


def fit(values,seed):
    keys=[k for k,*_ in values]
    answers=[v for k,v,*_ in values]
    width,salt,edges,schedule,pending=solve_graph(keys)
    targets=[label(k,v) for k,v in zip(keys,answers)]
    permutation=list(range(len(keys)))
    rng=Random(190000+seed)
    bins=defaultdict(list)
    for i,row in enumerate(values):
        bins[1 if row[2]==1 else 2 if row[2]<=3 else 4].append(i)
    for ids in bins.values():
        assert len(ids)>1
        rng.shuffle(ids)
        for i,j in zip(ids,ids[1:]+ids[:1]):permutation[i]=j
    assert all(k!=j for k,j in enumerate(permutation))
    def write(target):
        weights=[0]*(3*width)
        flips=0
        for i,x in schedule:
            error=forward(weights,edges[i])^target[i]
            weights[x]^=error
            flips+=error.bit_count()
        assert all(forward(weights,e)==y for e,y in zip(edges,target))
        return weights,flips
    weights,flips=write(targets)
    shuffled,_=write([label(k,answers[j]) for k,j in zip(keys,permutation)])
    naive=[0]*(3*width)
    online=[]
    def export(k,w):
        p=TMP/f'{seed}.{k}'
        p.write_bytes(struct.pack('<II',width,salt)+b''.join(v.to_bytes(64,'little') for v in w))
        return dict(sha=digest(p),size=p.stat().st_size)
    nets={'net':export('net',weights),'shuffle':export('shuffle',shuffled)}
    for epoch in range(8):
        changed=0
        for i,(e,target) in enumerate(zip(edges,targets)):
            error=forward(naive,e)^target
            naive[e[(i+epoch)%3]]^=error
            changed+=error.bit_count()
        count=sum(forward(naive,e)==y for e,y in zip(edges,targets))
        online.append(dict(correct=count,flips=changed))
        if not epoch:nets['one']=export('one',naive)
    nets['eight']=export('eight',naive)
    # Length-prefixed direct dictionary, no index or in-memory object overhead.
    table=b''.join(bytes([len(k),len(v)])+k.encode()+v.encode() for k,v in zip(keys,answers))
    (TMP/f'{seed}.dict').write_bytes(table)
    top=min(values,key=lambda r:(-r[2],r[1]))[1]
    return dict(seed=seed,n=len(values),width=width,salt=salt,pending=pending,flips=flips,
                online=online,table_bytes=len(table),table_sha=digest(TMP/f'{seed}.dict'),
                constant=top,permutation=permutation,nets=nets)


def main():
    start=cpu()
    data=load('train')
    verify(data['sources'])
    src=hashes(HERE/'write.py',RES/'train.json')
    records=unstore('train',data['sha'])
    trials=[]
    for s in SEEDS:
        t=cpu()
        info=fit(records[str(s)]['values'],s)
        info['cpu_ns']=cpu()-t
        trials.append(info)
        print(s,info['pending'],[t['correct'] for t in info['online']],info['table_bytes'],info['nets']['net']['size'])
    verify(src)
    put('fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
