"""Exact case-sensitive completion and evidence coverage, with separate selection costs."""
from common19 import *
from evaluate import select,candidates,question,double
from write import key_id


def metrics(train,records,fit,score,trial,tokens,result):
    idx=trial['seed']-900
    entries={k:r for k,*r in train['values']}
    lookup={k:t[0] for k,t in entries.items()}
    alt={k:train['values'][j][1] for k,j in zip(entries,fit['permutation'],strict=True)}
    assert all(lookup[k]!=alt[k] for k in entries)
    seen=Counter((k,v) for k,v,*_ in train['rows'])
    prompts=score['split']
    every=sorted({e[0] for e in records})
    forward=sorted({e[0] for e in records if not e[2]})
    positions={k:{key:j+prompts[k][0] for j,key in enumerate(every if k=='bare' else forward)}
               for k in ['bare','direct','rewrite','lower']}
    def text(arm,i):return bytes.fromhex(result[arm][i][1])
    def check(i,tok):
        choice=select(tok,lookup)
        assert result['net'][i][0]==(key_id(choice) if choice else 0)
        assert text('net',i)==lookup.get(choice,'').encode()
        assert text('shuffle',i)==alt.get(choice,'').encode()
        return choice
    stats=defaultdict(Counter)
    examples={}
    offset=0
    for k,v,r,doc,a,b,digest,length,ph,*flags in records:
        direct=positions['bare'][k]
        if r:
            cases=[('natural',offset,tokens[offset])]
            offset+=1
        else:
            cases=[(form,positions[form][k],candidates(question(k,form))) for form in ['direct','rewrite','lower']]
        n=seen[k,v]
        groups=['all']
        if n:
            groups+=['seen','one_doc' if n==1 else 'many_docs']
            if length>=64 and not flags[idx]:groups+=['clean']
            if entries[k][2]>1:groups+=['ambiguous']
        elif k in entries:groups+=['conflict']
        else:groups+=['missing']
        if k in entries:groups+=['known_key']
        gold=v.encode()
        for form,i,tok in cases:
            chosen=check(i,tok)
            pred=text('net',i)
            result18=result['base'][i].encode()
            assert len(result18)==64
            m=dict(total=1,oracle=int(text('net',direct)==gold),selected=int(chosen==k),
                 other=int(bool(chosen) and chosen!=k),empty=int(not chosen),auto=int(pred==gold),
                 dictionary=int(lookup.get(k)==v),one=int(text('one',direct)==gold),
                 eight=int(text('eight',direct)==gold),constant=int(v==fit['constant']),
                 shuffle=int(text('shuffle',i)==gold),base=int(result18.startswith(gold)))
            for group in groups:stats[form+'/'+group].update(m)
            if form=='natural':
                if n and pred==gold:tag='correct'
                elif n:tag='ambiguous'
                elif k in entries:tag='conflict'
                elif chosen:tag='unrelated'
                else:tag='empty'
                examples.setdefault(tag,dict(k=k,v=v,training=lookup.get(k,''),read=chosen,
                                            output=pred.decode(),doc=doc,offset=a))
    assert offset==len(tokens)
    for k in every:check(positions['bare'][k],[k])
    missing=[k for k in every if k not in entries]
    assert all(not result['net'][positions['bare'][k]][0] for k in missing)
    first={}
    for k,v,r,*_ in records:
        if not r and seen[k,v]:first.setdefault(k,v)
    tail=prompts['bare'][1]
    pairs=trial['paired']
    keys=list(first)
    assert pairs==[list(t) for t in zip(keys,keys[1:]+keys[:1])]
    multi=Counter()
    for j,(a,b) in enumerate(pairs):
        multi['direct_pairs']+=1
        multi['direct_joint']+=int(all(text('net',positions['direct'][k])==first[k].encode() for k in [a,b]))
        for d,(x,y) in enumerate(((a,b),(b,a))):
            success=[]
            for pos,role in enumerate(['first','second']):
                i=tail+4*j+2*d+pos
                chosen=check(i,candidates(double(x,y,role)))
                key=(x,y)[pos]
                hit=text('net',i)==first[key].encode()
                success.append(hit)
                multi[role+'_hit']+=int(hit)
                multi[role+'_selected']+=int(chosen==key)
                multi[role+'_oracle']+=int(lookup[key]==first[key])
            multi['pairs']+=1
            multi['joint']+=int(all(success))
    tail+=4*len(pairs)
    assert tail+len(entries)==trial['total']
    for i,k in enumerate(entries):assert check(tail+i,[k])==k
    for name in ('one','eight'):
        assert sum(text(name,tail+i)==lookup[k].encode() for i,k in enumerate(entries))==fit['online'][0 if name=='one' else -1]['correct']
    assert all(t['dictionary']==t['oracle'] for t in stats.values())
    assert stats['natural/seen']['total']>=50
    primary,clean=[stats['natural/'+k] for k in ['seen','clean']]
    gates=dict(storage=fit['pending'][-1]==0,known=primary['auto']*5>4*primary['total'],
               control=(primary['auto']-max(primary['constant'],primary['shuffle']))*10>3*primary['total'],
               clean=clean['auto']>max(clean['constant'],clean['shuffle']),
               rewrite=all((t['oracle']-t['auto'])*10<=t['total'] for t in
                           (stats[k+'/seen'] for k in ['direct','rewrite','lower'])),
               roles=all(multi[k+'_hit']*4>multi['pairs']*3 for k in ['first','second']))
    return dict(seed=trial['seed'],missing=len(missing),groups=stats,examples=examples,
                paired=multi,gates=gates)


def summary():
    data,train,fit,score,audit=map(load,['data','train','fit','score','audit'])
    for item in [data,train,fit,score,audit]:verify(item['sources'])
    records=unstore('evidence',data['sha'])
    bank=unstore('train',train['sha'])
    tokens=unstore('candidates',score['token_sha'])
    out=[]
    for t,r in zip(fit['trials'],score['trials'],strict=True):
        s=r['seed']
        assert s==t['seed']
        result=unstore(str(s),r['sha'])
        out.append(metrics(bank[str(s)],records,t,score,r,tokens,result))
    def add(rows):
        c=Counter()
        for d in rows:c.update(d)
        return dict(c)
    groups={k:add(t['groups'][k] for t in out) for k in out[0]['groups']}
    gates={k:all(t['gates'][k] for t in out) for k in out[0]['gates']}
    return dict(groups=groups,paired=add(t['paired'] for t in out),trials=out,gates=gates,
                missing=sum(t['missing'] for t in out))


if __name__=='__main__':
    start=cpu()
    src=hashes(HERE/'analyze.py',*[RES/f'{k}.json' for k in ('train','fit','data','score','audit')])
    result=summary()
    print(result['gates'],result['paired'])
    for k in ['natural/all','natural/seen','natural/missing','direct/seen','lower/seen']:
        print(k,result['groups'][k])
    put('summary',dict(sources=src,**result,cpu_ns=cpu()-start))
