"""Both nodes, from the checked-in source and records only. Standard library."""
from pathlib import Path
import sys,math,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rank import *
from predict import pick
import write
from analyze import summary
from coverage import summarize
from statistics import mean


def check_sources(group):
    for d in group.values():verify(d['sources'])


def verify19(a):
    data=unstore('train',a['train']['sha'])
    check_sources(a)
    details=a['summary']
    assert summary()=={k:v for k,v in details.items() if k not in ('sources','cpu_ns')}
    assert all(ok==(k!='roles') for k,ok in details['gates'].items())
    assert len(a['fit']['trials'])==4
    # Deterministic re-training writes temporary files only.
    prior=write.TMP
    try:
        with tempfile.TemporaryDirectory() as folder:
            write.TMP=Path(folder)
            for s,info in zip(SEEDS,a['fit']['trials'],strict=True):
                t=data[str(s)]
                counts=defaultdict(Counter)
                assert len(set((k,v,d) for k,v,d,*_ in t['rows']))==len(t['rows'])
                for k,v,*_ in t['rows']:counts[k][v]+=1
                for k,v,best,n,total in t['values']:
                    assert v==min(counts[k],key=lambda w:(-counts[k][w],w))
                    assert [counts[k][v],len(counts[k]),sum(counts[k].values())]==[best,n,total]
                assert write.fit(t['values'],s)=={k:v for k,v in info.items() if k!='cpu_ns'}
                assert info['pending'][-1]==0
                audit=a['audit']['train']['pools'][str(s)]
                assert audit['keys']==len(counts) and audit['votes']==len(t['rows'])
                raw=(write.TMP/f'{s}.net').read_bytes()
                for k,v,*_ in t['values']:
                    x=write.slots(k,info['salt'],info['width'])
                    terms=[raw[8+64*i:8+64*(i+1)] for i in x]
                    label=bytes(a^b^c for a,b,c in zip(*terms))
                    assert label[4]==len(v) and label[5:5+len(v)]==v.encode()
    finally:
        write.TMP=prior
    return data


def verify20(a,b,training):
    check_sources(b)
    r=b['data']['records']
    assert a['data']['range'][1]==b['data']['range'][0] and len(r)==1551
    assert len(set((t[0],t[1]) for t in r))==len(r)
    assert not ({t[6] for t in r}&{z[6] for z in unstore('evidence',a['data']['sha'])})
    before=b['summary']
    assert b['audit']['check']['prompts']['prompts_sha256']==b['data']['prompts']
    examples=[]
    seen=set()
    for j,s in enumerate(SEEDS):
        model=b['fit']['trials'][j]
        assert model['seed']==s
        def archived(name,h):
            p=RESULT/f'{s}.{name}.gz'
            assert digest(p)==h
            return json.loads(gzip.decompress(p.read_bytes()))
        rows=archived('learn',model['learning'])
        assert all(t[2]==(mix(key_id(t[0])^2019)%5==0) for t in rows)
        for k in ['rank','blind']:
            assert learn(rows,k=='rank',20000+s)==model[k]
        stored=archived('outputs',b['score']['trials'][j]['sha'])
        known={k:v for k,v,*_ in training[str(s)]['values']}
        groups=defaultdict(Counter)
        for i,(t,prediction) in enumerate(zip(r,stored,strict=True)):
            key,gold=t[:2]
            if key in known:
                assert prediction is None
                continue
            options,wrong,arms=prediction
            assert arms[:5]==pick(options,model)
            assert arms[5]==pick([x[:4]+[y] for x,y in zip(options,wrong,strict=True)],model)[3]
            matches=[z for z in options if z[0]==gold]
            assert len(matches)==b['coverage']['eligible'][j][i]
            exact,fold=b['coverage']['counts'][j][i]
            assert (not matches or exact) and 0<=exact<=fold
            tags=['missing']
            if not options:tags+=['empty']
            if not matches:tags+=['absent']
            else:
                tags+=['covered','mentioned' if matches[0][3] else 'alone']
                if len(options)>1:tags+=['competing']
            if t[7]>=64 and not t[9+j]:tags+=['clean']
            outputs={k:options[v][0] if v>=0 else '' for k,v in zip(
                ['freq','rule','blind','rank','select','swap'],arms,strict=True)}
            for tag in tags:
                z=groups[tag]
                z['n']+=1
                for k,v in outputs.items():
                    z[k]+=v==gold
                    z[k+'_answered']+=bool(v)
            if s==900 and i in (54,57,275,278,281,307,376,489):
                examples.append(dict(i=i,key=key,gold=gold,answers=outputs,n=len(options),doc=t[3]))
        val=before['trials'][j]
        assert val['groups']==groups and val['explicit']==sum(known.get(t[0])==t[1] for t in r)
        assert before['utility'][j]==2*groups['missing']['select']-groups['missing']['select_answered']
    for k,d in before['all'].items():
        for key,v in d.items():assert v==sum(x['groups'][k][key] for x in before['trials'])
    for k,test in before['tests'].items():
        for name,param in [('missing','delta'),('clean','clean')]:
            gains=[]
            for trial in before['trials']:
                g=trial['groups'][name]
                gains.append((g['rank']-g[k])/g['n'])
            assert math.isclose(mean(gains),test[param])
            if name=='missing':assert gains==test['by_pool'] and test['wins']==sum(z>0 for z in gains)
    assert not before['passed']['rule'] and not before['passed']['select']
    assert summarize(r,training,b['coverage']['counts'],b['coverage']['eligible'])==b['coverage']['stats']
    return examples


def snapshot():
    a,b=[{p.stem:read(p) for p in sorted(root.glob('*.json'))} for root in [RES,RESULT]]
    training=verify19(a)
    examples=verify20(a,b,training)
    costs=[{k:v['cpu_ns']/1e9 for k,v in d.items()} for d in [a,b]]
    assert all(sum(x.values())<900 for x in costs)
    original=a['summary']
    trials=a['fit']['trials']
    pooled={}
    for width in (1,2,4):
        values=[v['stats'] for v in b['coverage']['stats'] if len(v['pools'])==width]
        pooled[str(width)]={k:sum(x[k] for x in values) for k in values[0]}
    return dict(original=original,extra=b['summary'],ex=examples,scope=pooled,cpu=costs,
            audits=[a['audit']['train'],b['audit']['check']],online=[sum(v['online'][i]['correct'] for v in trials)
                       for i in range(8)],table=sum(v['table_bytes'] for v in trials),
            size=sum(v['nets']['net']['size'] for v in trials),
            timings=[t['clocks']['net'] for t in a['score']['trials']],
            train=[x['stats'] for x in [a['data'],b['data']]],
            index=[t for group in ['pilot','rest'] for t in b[group]['trials']])


if __name__=='__main__':
    body=(P/'report.html').read_text().split('id="data">')[1].split('</script>')[0]
    assert json.loads(body)==snapshot()
    print('PASS A19–20: source hashes, binary replay, queries, ranking refit, coverage and offline HTML')
