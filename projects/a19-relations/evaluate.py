"""No target values or lengths are passed to either C++ predictor."""
from common19 import *
from write import key_id
import re
from concurrent.futures import ThreadPoolExecutor

SINGLE=('direct','rewrite','lower')
NAMES=('net','shuffle','one','eight')


def question(k,form):
    return {'direct':f'What does {k} stand for?', 'rewrite':f'{k} appears in the article. Please write its complete name.',
            'lower':f'Could you expand {k.lower()} for me?'}[form].encode()


def double(a,b,role):
    return f'Consider {a} and {b}. Expand the {role} abbreviation.'.encode()


def layout(records,prefix):
    prompts=[]
    keys=sorted({e[0] for e in records})
    split={}
    def section(name,values):
        start=len(prompts)
        prompts.extend(values)
        split[name]=[start,len(prompts)]
    section('natural',(p for p in prefix if p))
    forward=sorted({e[0] for e in records if not e[2]})
    for name in SINGLE:section(name,(question(k,name) for k in forward))
    section('bare',(k.encode() for k in keys))
    return prompts,split


def candidates(text):
    return [x.decode() for x in re.findall(rb'[A-Za-z]+',text) if 3<=len(x)<=6]


def select(tokens,mapping):
    best=[]
    for x in tokens:
        if x.upper() in mapping:best.append(x)
    upper=[x for x in best if x.isupper()]
    return (upper or best)[-1].upper() if best else ''


def encode(prompts):
    return b''.join(bytes([len(x)])+x for x in prompts)


def invoke(core,net,path,rounds):
    dst=TMP/(net.name+'.out')
    ns,n,check=map(int,run(core,TMP/'query',net,path,dst,rounds).split())
    data=dst.read_bytes()
    i=0
    rows=[]
    while i<len(data):
        key,l=struct.unpack_from('<IB',data,i)
        i+=5
        value=data[i:i+l]
        i+=l
        assert bool(key)==bool(l)
        rows.append([key,value.hex()])
    assert i==len(data) and len(rows)==n
    return dict(ns=ns,n=n,check=check,rounds=rounds),rows


def score(seed,t,train,records,tokens,single,split,core):
    start=time.thread_time_ns()
    files={k:TMP/f'{seed}.{k}' for k in NAMES}
    for k,p in files.items():assert digest(p)==t['nets'][k]['sha']
    mapping={k:v for k,v,*_ in train['values']}
    learned={(k,v) for k,v,*_ in train['rows']}
    known={}
    for k,v,r,*_ in records:
        if not r and (k,v) in learned:known.setdefault(k,v)
    partner=list(known)
    doubles=[]
    paired=[]
    for a,b in zip(partner,partner[1:]+partner[:1]):
        paired.append([a,b])
        for u,v in [(a,b),(b,a)]:
            for role in ('first','second'):doubles.append(double(u,v,role))
    path=TMP/f'{seed}.queries'
    allqueries=single+doubles+list(k.encode() for k in mapping)
    path.write_bytes(encode(allqueries))
    clocks={}
    result={}
    for name,p in files.items():
        clocks[name],result[name]=invoke(core,p,path,10 if name=='net' else 1)
    assert all(len(x)==len(allqueries) for x in result.values())
    keys={key_id(k):k for k in mapping}
    for i,query in enumerate(allqueries):
        chosen=select(candidates(query),mapping)
        k,hexvalue=result['net'][i]
        assert k in keys or not k
        assert chosen==keys.get(k,'') and bytes.fromhex(hexvalue)==mapping.get(chosen,'').encode()
        assert result['shuffle'][i][0]==k
    # The base model gets a raw prompt once per distinct input. Repeated
    # questions with different reference expansions share the same output.
    base=[OLD/f'{seed}.64.4096.tree',OLD/f'{seed}.64.4096.gate',ROOT/f'.runtime/a15/{seed}.long',
          ROOT/f'.runtime/a18/{seed}.pack']
    prior=next(r['runs']['4096'] for r in read(A14/'results/fit.json')['trials']
               if r['seed']==seed and r['mb']==64)
    expected=[prior['tree']['sha'],prior['gate']['sha'],read(HERE.parent/'a15-long-context/results/fit.json')
              ['trials'][str(seed)]['long']['sha']['long'],read(A18/'results/fit.json')['trials'][str(seed)]['sha']]
    assert list(map(digest,base))==expected
    dst=TMP/f'{seed}.prefixes'
    run(core,TMP/'base',*base,TMP/'base-input',dst)
    out=dst.read_bytes()
    n=split['bare'][0]
    assert len(out)==64*n
    values=[out[i:i+64].decode() for i in range(0,len(out),64)]
    assert list(map(digest,base))==expected
    result['base']=values
    sha=store(str(seed),result)
    print(seed,len(paired),len(single),n,clocks['net']['ns'],flush=True)
    return dict(seed=seed,paired=paired,sha=sha,clocks=clocks,total=len(allqueries),input=digest(path),
                thread_parent_ns=time.thread_time_ns()-start)


def main():
    start=cpu()
    train=load('train')
    fit=load('fit')
    data=load('data')
    for d in [train,fit,data]:verify(d['sources'])
    src=hashes(HERE/'evaluate.py',HERE/'PROBES.md',HERE/'src/read.hpp',HERE/'src/query.cpp',HERE/'src/base.cpp',
               RES/'data.json',RES/'train.json',RES/'fit.json',A14/'results/fit.json',A18/'results/fit.json',
               HERE.parent/'a15-long-context/results/fit.json',A18/'src/pack.hpp',A17/'src/cue.hpp',
               HERE.parent/'a16-repeat/src/repeat.hpp',HERE.parent/'a15-long-context/src/long.hpp',
               HERE.parent/'a11-document-memory/src/memory.hpp',HERE.parent/'a06-byte-gates/src/utf8.hpp')
    build('query')
    build('base')
    records=unstore('evidence',data['sha'])
    examples=unstore('train',train['sha'])
    p=TMP/'prefixes'
    assert digest(p)==data['prompts']
    buf=p.read_bytes()
    i=0
    prefix=[]
    for t in records:
        n=buf[i]
        row=buf[i+1:i+1+n]
        i+=1+n
        assert sha256(row).hexdigest()==t[8] and (bool(n)==bool(t[2]))
        if n:assert row.endswith(t[0].encode()+b' (') and t[1].lower().encode() not in row.lower()
        prefix.append(row)
    assert i==len(buf)
    tokens=[candidates(p) for p in prefix if p]
    prompts,split=layout(records,prefix)
    (TMP/'base-input').write_bytes(encode(prompts[:split['bare'][0]]))
    def loop(i):
        return [score(seed,fit['trials'][seed-900],examples[str(seed)],records,tokens,prompts,split,(1,9)[i])
                for seed in SEEDS[i::2]]
    with ThreadPoolExecutor(2) as ex:
        trials=sorted(sum(ex.map(loop,[0,1]),[]),key=lambda t:t['seed'])
    verify(src)
    put('score',dict(sources=src,token_sha=store('candidates',tokens),split=split,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
