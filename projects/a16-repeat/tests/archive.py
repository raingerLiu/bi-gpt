"""Check both A15 and A16 from the repository only. Python standard library."""
from pathlib import Path
from statistics import mean,median
from hashlib import file_digest
from math import isclose,prod
from collections import Counter
import gzip,json,sys,struct

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
A15=HERE.parent/'a15-long-context'
A14=HERE.parent/'a14-memory-scale'
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer
SEEDS=range(900,904)
ARMS=['big','small','long','short','wrong','null']
A=['pilot-fit','pilot','fit','data','score','summary','bench','zero','collisions','probe','trace']
B=['data','measure','sampling','qa','paths','summary']
STATES=[0xD459A721,*range(150001,150005),*range(160001,160006)]
EXAMPLES={4793:[' shopping c',' shipping c'],3952:[' to identif',' he identif'],
          1883:[' for the op',' put the op'],466:[' and just t',' out just t']}


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def eq(a,b):
    assert isclose(a,b,abs_tol=1e-10),(a,b)


def load(node,name):
    return read(node/'results'/f'{name}.json')


def raw(node,name,h):
    p=node/'results'/f'{name}.json.gz'
    assert digest(p)==h
    return json.loads(gzip.decompress(p.read_bytes()))


def records(a,b):
    p=raw(A15,'pilot',a['pilot']['sha'])
    all15=raw(A15,'score',a['score']['sha'])
    assert all15[:1]==p and a['pilot']['advance']
    first={(r['seed'],r['group']):r['docs'] for r in all15}
    assert len(first)==8 and a['score']['arms']==ARMS
    second={(r['seed'],r['group']):r['docs'] for r in raw(HERE,'docs',b['measure']['sha'])}
    assert len(second)==12 and b['measure']['arms']==ARMS+['fix']
    for tag,docs in first.items():
        s,g=tag
        new=second[s,'previous' if g=='hold' else g]
        for rows,current in zip(docs,new,strict=True):
            for k,n,lh,sh,wh,big,small,long,short,wrong,null in rows:
                assert 0<=lh<=n and 0<=sh<=n and 0<=wh<=n
                if not k&1:assert long==small==wrong==null and lh==wh==0
                if not k&2:assert short==small and sh==0
                if k&8:assert k&3==3 and lh+sh<=n
            assert sum(x[1] for x in rows)==current[0]
            for j in range(6):eq(sum(x[5+j] for x in rows),current[5+j])
    for v in a['summary']['audit']['checks']:
        doc=first[v['seed'],v['group']][v['index']]
        assert sum(x[1] for x in doc)==v['bytes']
        for j,k in enumerate(ARMS):
            assert abs(v[k]-sum(x[5+j] for x in doc))/v['bytes']<1e-9
    assert len(a['summary']['audit']['checks'])==16
    for v in a['collisions']['trials']:
        assert not any(v['aliases'])
        for j,g in enumerate(['dev','hold'],2):
            assert sum(x[1] for doc in first[v['seed'],g] for x in doc if x[0]&1)==v['matches'][j]
    for g in ['dev','hold']:
        for part,mask,value in [('long',1,1),('miss',1,0),('conflict',8,8),('short',2,2)]:
            d=[x for s in SEEDS for doc in first[s,g] for x in doc if x[0]&mask==value]
            rec=a['summary']['groups'][g]
            stats=rec['parts'][part]
            assert sum(x[1] for x in d)==stats['n']
            eq(stats['fraction'],stats['n']/(4*rec['size']))
            for j in range(3):eq(stats['rates'][j],sum(x[2+j] for x in d)/stats['n'])
            for j,k in enumerate(ARMS):
                eq(stats['contribution'][k],sum(x[5+j]-x[7] for x in d)/(4*rec['size']))
    for (s,g),docs in second.items():
        for x in docs:
            assert 0<=x[2]<=x[1]<=x[0]
            assert abs((x[-1]-x[7])-(x[4]-x[3]))<1e-9*x[0]
            if not x[1]:
                assert x[3]==x[4]==0
                eq(x[-1],x[7])
    for key,summary in [('long',a['summary']),('fix',b['summary'])]:
        for group,stats in summary['groups'].items():
            g='previous' if key=='long' and group=='hold' else group
            overlap=a['data']['overlap']['hold'] if g=='previous' else b['data']['overlap'][g]
            docs=[second[s,g] for s in SEEDS]
            assert all(len(v)==stats['docs'] and sum(x[0] for x in v)==stats['size'] for v in docs)
            if key=='fix':
                assert sum(x[1] for x in docs[0])==stats['marked']
                for j in [0,1]:eq(sum(x[3+j] for v in docs for x in v)/(stats['marked']*4),stats['rare_bpb'][j])
            levels=stats['bpb'] if key=='fix' else stats['parts']['all']['bpb']
            for j,k in enumerate(ARMS+['fix'],5):
                if k in levels:eq(sum(x[j] for v in docs for x in v)/(4*stats['size']),levels[k])
                if k not in stats['tests']:continue
                t=stats['tests'][k]
                runs=[]
                for s,v in zip(SEEDS,docs):
                    dif=[x[j]-x[7 if key=='long' else -1] for x in v]
                    w=[x[0] for x in v]
                    def gain(drop):
                        return sum(z for i,z in enumerate(dif) if i not in drop)/sum(z for i,z in enumerate(w) if i not in drop)
                    runs.append(dict(mean=gain(set()),clean=gain(set(overlap[str(s)])),
                                     trim=gain({w.index(max(w))}),macro=mean(x/y for x,y in zip(dif,w))))
                for f in runs[0]:eq(t[f],mean(r[f] for r in runs))
                for r,y in zip(runs,t['by_seed'],strict=True):eq(r['mean'],y)
                assert sum(r['mean']>0 for r in runs)==t['wins']
                if k in ('big','short','null'):
                    assert all(t[f]>0 for f in runs[0])
                    if group=='hold':
                        assert t['mean']>=(.01 if k=='big' else .005) and t['wins']==4 and t['ci'][0]>0
        assert summary['text_passed']
    assert b['summary']['groups']['hold']['tests']['long']['mean']>=-.001


def probe(a):
    r=raw(A15,'probe',a['probe']['sha'])
    assert len(r['positions'])==135445
    for u,v in r['positions']:assert u[0]!=v[0]
    samples={}
    for t,answers in zip(a['probe']['trials'],r['answers'],strict=True):
        assert len(answers)==len(r['positions'])
        if t['seed']==900:
            for i,pair in EXAMPLES.items():
                assert all(len(k)==11 for k in pair) and pair[0][-7:]==pair[1][-7:]
                samples[i]=dict(prompts=pair,values=answers[i],positions=r['positions'][i])
        for j,arm in enumerate(ARMS,2):
            row=t['counts']['all'][arm]
            assert row['joint']==sum(u[j]==u[0] and v[j]==v[0] for u,v in answers)
            assert row['swapped']==sum(u[j]==v[0] and v[j]==u[0] for u,v in answers)
            assert row['changed']==sum(u[j]!=v[j] for u,v in answers)
        assert t['counts']['none']['pairs']==sum(not(u[1] or v[1]) for u,v in answers)
        assert all(u[0]!=v[0] and u[2]==v[2] and u[5]==v[5] for u,v in answers)
    return samples


def generation(a,b):
    old={t['seed']:t['runs'] for t in load(A14,'fit')['trials'] if t['mb']==64}
    for s in SEEDS:
        t=a['fit']['trials'][str(s)]
        for x in t.values():
            assert x['size']+x['state']<=4*1024**2 and x['peak']<6*1024**2
    for k,m in a['bench']['models'].items():
        for r in ['tree','gate']:assert m['train'][r]['sha']==old[900]['4096' if k=='long' else '8192'][r]['sha']
        if k=='long':assert m['train']['table']['sha']['long']==a['fit']['trials']['900']['long']['sha']['long']
        eq(m['train_s'],sum(sum(v['ns']) for v in m['train'].values())/1e9)
        assert len(m['runs'])==3 and len({r['sha'] for r in m['runs']})==1
        eq(m['us'],median(r['ns'] for r in m['runs'])/1e10)
        eq(m['known_s'],m['train_s']+10*m['us'])
        eq(m['ratio'],369000000/m['known_s'])
    trace=raw(A15,'trace',a['trace']['sha'])
    assert len(trace)==a['bench']['models']['long']['diversity']['longest']==1102
    for r in trace:
        for j,p in enumerate(r['probs']):eq(prod(r['q'][8*j:8*j+8])/2**128,p)
    assert all(r['probs']==trace[-1]['probs'] for r in trace[32:])
    assert len(a['trace']['trials'])==25
    v=b['sampling']
    fresh={(t['use'],t['state']):t for t in v['trials']}
    for s in STATES:
        z=fresh[True,s]['diversity']
        assert z['longest']<1000 and min(z['unique8'])>=(32768-7)/2 and z['ok']
    assert len(fresh)==15 and all(fresh[False,s]['diversity']['longest']>=1000 for s in STATES[5:])
    logs=fresh[True,STATES[0]]['logs']
    assert len(logs)==3 and len({r['sha'] for r in logs})==1
    eq(v['us'],median(t['ns'] for t in logs)/1e10)
    eq(v['train_s'],a['bench']['models']['long']['train_s'])
    eq(v['known_s'],v['train_s']+10*v['us'])
    eq(v['ratio'],369000000/v['known_s'])
    assert v['us']<=4.24 and v['known_s']<=36900 and v['passed'] and b['summary']['retain']
    for u,w in zip(b['measure']['stable'],b['summary']['stable'],strict=True):
        assert len(u)==256 and list(max((prod(q)/2**128,j) for j,q in enumerate(u)))==w
    return trace


def questions(a,b):
    qa=b['qa']
    assert digest(A15/'results/qa.jsonl')==a['bench']['qa']
    old={t['id']:t for t in map(json.loads,(A15/'results/qa.jsonl').read_text().splitlines())}
    for bank,d in qa['stats'].items():
        name=f'{bank}-qa.jsonl' if bank in ('base','gen') else 'diag/diag-qa.jsonl'
        qs=[r for r in map(json.loads,(ROOT/'shared/datasets'/name).read_text().splitlines()) if r.get('split',bank)==bank]
        resp={q['id']:qa['rows'][q['id']]['raw'].split('\n')[0] for q in qs}
        assert d['fix']==compare(qs,resp)
        assert d['static']==compare(qs,{q['id']:static_answer(q['q']) for q in qs})
        if bank in ('base','gen'):
            cold=a['zero']['banks'][bank]['raw']
            assert d['zero']==compare(qs,{k:v.split('\n')[0] for k,v in cold.items()})
            assert all(qa['rows'][k]['raw']==old[k]['answers']['long']['raw'] for k in resp)
    p=b['paths']
    data=raw(HERE,'paths',p['sha'])
    assert len(p['ids'])==196 and all(qa['rows'][i]['raw'].startswith(p['tail']) for i in p['ids'])
    values=[struct.unpack('<255I',bytes.fromhex(x)) for x in data['values']]
    assert len(set(values))==len(values) and len(data['rows'])==197*16
    rng=STATES[0]
    for i,x in enumerate(p['tail'].encode()):
        rows=data['rows'][i::16]
        empty=rows.pop()
        counter=Counter(z for f,z in rows)
        assert p['steps'][i]==dict(distinct=len(counter),top=max(counter.values()),empty=counter[empty[1]],
                 doc=sum(f&1 for f,z in rows),table=sum(f>>1 for f,z in rows))
        prefix=1
        for k in range(8):
            rng^=(rng<<13)&0xffffffff
            rng^=rng>>17
            rng^=(rng<<5)&0xffffffff
            y=(x>>(7-k))&1
            assert all((values[j][prefix-1]>rng>>16)==y for j in counter)
            prefix=2*prefix+y
    return dict(rare=sum(t['frequency']<20 for t in old.values()),overlap=sum(t['overlap16'] for t in old.values()))


def snapshot():
    a,b=[{k:load(node,k) for k in keys} for node,keys in [(A15,A),(HERE,B)]]
    for v in [*a.values(),*b.values()]:
        for k,h in v['sources'].items():assert digest(ROOT/k)==h,k
    assert a['data']['range'][0]==load(A14,'data')['range'][1]+1
    assert b['data']['range'][0]==a['data']['range'][1]+1
    records(a,b)
    examples=probe(a)
    tr=generation(a,b)
    bank=questions(a,b)
    cpu=[{k:v['cpu_ns']/1e9 for k,v in group.items()} for group in [a,b]]
    assert sum(cpu[0].values())<1800 and sum(cpu[1].values())<1200
    return json.loads(json.dumps(dict(a=a['summary']['groups'],b=b['summary']['groups'],
        old=a['bench']['models'],new=b['sampling'],trials=a['trace']['trials'],
        trace=[tr[j-1] for j in (2,4,7,11,16,24,32,33,1102)],qa=b['qa']['stats'],bank=bank,
        examples=examples,probe=a['probe']['trials'],paths=b['paths']['steps'],cpu=cpu,states=STATES)))


if __name__=='__main__':
    x=snapshot()
    page=(HERE/'report.html').read_text()
    assert json.loads(page.split('id="data">')[1].split('</script>')[0])==x
    print('PASS A15–16: both sets, controls, scores, 135445 pairs, 10 streams, QA paths, hashes and report')
