"""Train using forward mentions only. Keep document and key identifiers out of features."""
from names import *
from write import mix,key_id
from random import Random
from functools import lru_cache

WORD=re.compile(rb'[a-z]{4,}')
BASE=24


def sources20(*paths):
    return source20(P/'PLAN.md',P/'rank.py',RESULT/'pilot.json',RESULT/'rest.json',A19/'write.py',
                    A14/'results/data.json',*paths)


def inputs20(s):
    entry=next(x for n in ['pilot','rest'] for x in get20(n)['trials'] if x['seed']==s)
    p=WORK/f'{s}.names'
    assert digest(p)==entry['sha']
    words=json.loads(gzip.decompress(p.read_bytes()))
    stream=OLD/f'{s}.64.base'
    assert digest(stream)==read(A14/'results/data.json')['pools'][str(s)]['levels']['64']['base']
    docs=list(dociter(stream))
    return words,docs


def features(names,docs,k,ctx,exclude=()):
    # Use a bounded byte neighbourhood for each training mention.
    q=set(WORD.findall(ctx.lower()))
    q.discard(k.lower().encode())
    ans=[]
    for v,examples in sorted(names.get(k,{}).items()):
        keep=[r for r in examples if r[0] not in exclude]
        if not keep:continue
        n=len(keep)
        full=sum(r[2] for r in keep)
        co=sum(r[3] for r in keep)
        both=sum(r[2]&r[3] for r in keep)
        length=len(v)
        terms=v.split()
        f=[n>=x for x in [2,3,5,10]]+[full>=x for x in [1,2,4]]+[co>=x for x in [1,2,4]]
        f+=[both>=x for x in [1,2]]+[full==n,co==n,len(terms)>len(k),length>=20,length>=32,
                max(map(len,terms))>=10,min(map(len,terms))<=2,len(terms[0])>=6,len(terms[-1])>=6,
                'of' in terms,'and' in terms,'the' in terms]
        assert len(f)==BASE
        name_words=set(WORD.findall(v.lower().encode()))
        direct=len(q&name_words)
        longest=count=rare=0
        allhits=set()
        for i,pos,_,_ in keep:
            d=docs[i]
            context=d[max(pos-128,0):pos]+b' '+d[pos+length:pos+length+128]
            shared=q&set(WORD.findall(context.lower()))
            count+=bool(shared)
            longest=max(longest,len(shared))
            rare=max(rare,max(map(len,shared),default=0))
            allhits.update(shared)
        f+=[direct>0,direct>1,len(q&name_words)==len(name_words) and direct>0,
            count>0,count>1,count>3,longest>1,longest>2,len(allhits)>2,rare>=7,rare>=9,
            bool(count and full),bool(count and co),bool(direct and full),bool(direct and co)]
        bits=sum(1<<j for j,active in enumerate(f) if active)
        ans.append((v,n,full,co,bits))
    return ans


def score(x,weights):
    z=x[4]
    total=0
    while z:
        b=z&-z
        total+=weights[b.bit_length()-1]
        z-=b
    return total


def best(options,w):
    return max(options,key=lambda x:score(x,w),default=None)


def learn(rows,context,seed):
    weights=[0]*39
    cumulative=[0]*39
    work=[]
    for k,v,cal,options in rows:
        if cal or len(options)<2:continue
        gold=next((x for x in options if x[0]==v),None)
        if gold:work.append((gold,[x for x in options if x!=gold]))
    rng=Random(seed)
    history=[]
    for _ in range(12):
        rng.shuffle(work)
        errors=0
        for gold,others in work:
            rival=best(others,weights)
            if score(gold,weights)<=score(rival,weights):
                errors+=1
                for i in range(39 if context else BASE):
                    weights[i]+=((gold[4]>>i)&1)-((rival[4]>>i)&1)
            for i,x in enumerate(weights):cumulative[i]+=x
        history.append(errors)
    outcomes=[]
    for k,v,cal,options in rows:
        if not cal or not options:continue
        x=best(options,cumulative)
        outcomes.append((score(x,cumulative),1 if x[0]==v else -1))
    threshold=max(z for z,_ in outcomes)+1
    utility=0
    for z in sorted(set(a for a,_ in outcomes),reverse=True):
        gain=sum(v for a,v in outcomes if a>=z)
        if gain>utility:threshold,utility=z,gain
    return dict(weights=cumulative,history=history,comparisons=len(work),threshold=threshold,
                calibration=len(outcomes),positive=sum(y>0 for _,y in outcomes),utility=utility)


def fit(s,examples):
    names,docs=inputs20(s)
    exclude=defaultdict(set)
    for k,v,i,*_ in examples:exclude[k].add(i)
    rows=[]
    for k,v,i,pos,*_ in examples:
        d=docs[i]
        ctx=d[max(0,pos-128+len(k)+2):pos]
        if v.lower().encode() in ctx.lower():continue
        options=features(names,docs,k,ctx,exclude[k])
        rows.append((k,v,mix(key_id(k)^2019)%5==0,options))
    result={tag:learn(rows,tag=='rank',20000+s) for tag in ('rank','blind')}
    result['rows']=len(rows)
    result['seed']=s
    raw=json.dumps(rows,separators=(',',':')).encode()
    path=RESULT/f'{s}.learn.gz'
    path.write_bytes(gzip.compress(raw,mtime=0))
    result['learning']=digest(path)
    print(s,[(k,result[k]['comparisons'],result[k]['calibration'],result[k]['positive'],
              result[k]['threshold'],result[k]['utility']) for k in ['rank','blind']],flush=True)
    return result


def main():
    start=cpu()
    for key in ['pilot','rest']:verify(get20(key)['sources'])
    src=sources20(RES/'fit.json')
    train=unstore('train',load('train')['sha'])
    trials=[]
    for s in SEEDS:
        t=cpu()
        v=fit(s,train[str(s)]['rows'])
        trials.append(dict(v,cpu_ns=cpu()-t))
    verify(src)
    dump('fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
