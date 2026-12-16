"""Run from Git without FineWeb, private weights, NumPy or compiled helpers."""
from pathlib import Path
import gzip,json,sys,struct,hashlib,math
from statistics import median,mean
from collections import Counter
P=Path(__file__).resolve().parents[1]
ROOT=P.parents[1]
A17=P.parent/'a17-distant-cues'
R=P/'results'
L=A17/'results'
A16=P.parent/'a16-repeat/results'
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer
ARMS=['base','near','far','joint']
STATES=[0xD459A721,*range(150001,150005),*range(160001,160006)]
SEEDS=range(900,904)


def get(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def eq(x,y,tol=1e-10):
    assert math.isclose(x,y,rel_tol=1e-10,abs_tol=tol),(x,y)


def unpack(p,h):
    assert digest(p)==h
    return gzip.decompress(p.read_bytes())


def check_docs(a,b):
    tables=[{(t['seed'],t['group']):t for t in data['score']['trials']} for data in [a,b]]
    for t in tables:assert len(t)==8
    assert a['pilot']['advance'] and a['pilot']['trials'][0]==tables[0][900,'dev']
    assert b['pilot']['trials'][0]==tables[1][900,'dev']
    error=[]
    for r in b['audit']['rows']:
        key=r['seed'],r['group']
        x,y=[t[key]['docs'][r['index']] for t in tables]
        assert x[0]==y[0]==r['n']
        error.extend(abs(v-w)/r['n'] for v,w in zip([*x[2:5],*y[3:5],y[6]],r['scores'],strict=True))
    assert len(error)==96 and max(error)<1e-9
    eq(max(error),b['summary']['error'])
    for g,stats in b['summary']['groups'].items():
        samples={k:[] for k in stats['scores']}
        for s in SEEDS:
            x,y=[t[s,g]['docs'] for t in tables]
            w=[z[0] for z in x]
            assert w==[z[0] for z in y] and sum(w)==stats['size'] and len(x)==stats['docs']
            for u,v in zip(x,y,strict=True):
                eq(u[2],v[1])
                eq(u[4],v[2])
            for t,keys,offset in [(x,['base','far','near','shuffle17','slice','word'],2),
                                  (y,['base','near','quant','joint','shuffle','full'],1)]:
                for j,k in enumerate(keys,offset):
                    if len(samples[k])==s-900:samples[k].append([r[j] for r in t])
        for k,v in samples.items():eq(sum(map(sum,v))/(4*sum(w)),stats['scores'][k])
        for target,tests in stats['tests'].items():
            for other,expected in tests.items():
                vals=[]
                for j,s in enumerate(SEEDS):
                    diff=[p-q for p,q in zip(samples[other][j],samples[target][j])]
                    def weighted(drop):
                        return sum(u for i,u in enumerate(diff) if i not in drop)/sum(v for i,v in enumerate(w) if i not in drop)
                    vals.append(dict(mean=weighted(set()),clean=weighted(set(a['data']['overlap'][g][str(s)])),
                        macro=mean(p/q for p,q in zip(diff,w)),trim=weighted({w.index(max(w))})))
                    eq(vals[-1]['mean'],expected['by_seed'][j])
                for field in vals[0]:eq(mean(t[field] for t in vals),expected[field])
                assert sum(t['mean']>0 for t in vals)==expected['wins']
                if target=='joint':
                    assert all(expected[f]>0 for f in vals[0])
                    if g=='hold':
                        assert expected['wins']==4 and expected['ci'][0]>0
                        assert expected['mean']>={'base':.015,'near':.002,'shuffle':0}[other]
    assert not b['summary']['tests']['far']['passed'] and b['summary']['tests']['joint']['passed']
    return tables


def check_pairs(a,b,tables):
    groups={}
    for g in ['dev','hold']:
        meta=a[g+'-pairs']
        raw=unpack(L/f'{g}.pairs.gz',meta['packed'])
        assert hashlib.sha256(raw).hexdigest()==meta['sha']
        items=list(struct.iter_unpack('<4I4B',raw))
        assert len(items)==meta['count'] and sum(t[6] for t in items)==meta['clean']
        assert all(x[0]<x[2] and min(x[1],x[3])>=64 and x[4]!=x[5] and 11<=x[7]<64 for x in items)
        def group():return [0,0,0,0,0,0]
        acc={k:group() for k in ['all','novel','exact11','same15','same23','no_full']}
        for s in SEEDS:
            far,pack=[t[s,g] for t in tables]
            u=unpack(L/f'{s}.{g}.gz',far['sha'])
            v=unpack(R/f'{s}.{g}.gz',pack['sha'])
            n,m=meta['count'],meta['clean']
            assert len(u)==48*n+128*512 and len(v)==20*m+128*72
            assert m==pack['n']
            z=0
            total=group()
            gapfar=0
            for i,(_,_,_,_,x,y,clean,common) in enumerate(items):
                if not clean:continue
                flags=u[2*i]|u[2*i+1]
                assert not flags&4
                p,q=u[2*n+30*i+5:2*n+30*i+7]
                r,t=u[2*n+30*i+20:2*n+30*i+22]
                assert p==r and u[2*n+30*i+7]==u[2*n+30*i+22]
                assert u[2*n+30*i+8]==t and u[2*n+30*i+23]==q
                gapfar+=struct.unpack_from('<i',u,32*n+16*i+8)[0]
                one,two=v[8*z:8*z+4],v[8*z+4:8*z+8]
                assert one[1]==two[0] and two[1]==one[0] and one[3]==two[3]
                delta=struct.unpack_from('<i',v,8*m+12*z)[0]
                active=['all']
                if not flags&1:active.append('novel')
                if common==11:active.append('exact11')
                if common>=15:active.append('same15')
                if common>=23:active.append('same23')
                if not flags&2:active.append('no_full')
                for dest in [total,*[acc[k] for k in active]]:
                    dest[0]+=1
                    dest[1]+=delta
                    dest[2]+=int(one[0]==x and two[0]==y)
                    dest[3]+=int(one[0]==y and two[0]==x)
                    dest[4]+=one[0]!=two[0]
                    dest[5]+=(one[0]==x)+(two[0]==y)
                z+=1
            assert z==m
            stat=pack['cue']['joint']
            assert total[2:]==[stat[k] for k in ('joint','reverse','changed','correct')]
            eq(total[1]/m/1e6,pack['cue']['exchange']['bpb']-stat['bpb'],5.01e-7)
            p=far['groups']['clean']
            eq(gapfar/m/1e6,p['cut_exchange']['bpb']-p['cut_far']['bpb'],5.01e-7)
            if g=='hold':assert total[1]/m/1e6>.01 and total[2]>total[3]
        groups[g]={k:dict(n=n,gap=v/n/1e6,joint=x,reverse=y,changed=t,hits=h)
                   for k,(n,v,x,y,t,h) in acc.items()}
    return groups


def questions(b):
    qa=b['qa']
    before=get(A16/'qa.json')
    root=ROOT/'shared/datasets'
    raw=unpack(R/'condition.gz',qa['probe']['sha'])
    offset=0
    costs={}
    path={}
    for key,length in qa['probe']['lengths'].items():
        v=list(struct.iter_unpack('<4H',raw[offset:offset+length*64]))
        assert len(v)==length*8 and min(map(min,v))>0
        costs[key]=[math.fsum(16-math.log2(x) for x in col)/length for col in zip(*v)]
        if '/' not in key:path[key]=v
        offset+=length*64
    assert offset==len(raw)
    diag=[q for q in map(json.loads,(root/'diag/diag-qa.jsonl').read_text().splitlines()) if q['split'] in ['reverse','comp']]
    assert len(path)==197
    clusters={}
    for k,arm in enumerate(ARMS):
        records=qa['probe']['arms'][arm]
        sizes=[]
        for i in range(16):
            def cell(x):return tuple(z[k] for z in path[x][8*i:8*i+8])
            col=Counter(cell(q['id']) for q in diag)
            sizes.append(len(col))
            assert 196-col[cell('empty')]==records['path'][i]
        clusters[arm]=sizes
        for group,t in records['binding'].items():
            gaps=[]
            for bank,x,y,xx,xy,yx,yy in qa['probe']['pairs']:
                if group in ('all',bank):
                    gaps.append((costs[yx][k]-costs[xx][k],costs[xy][k]-costs[yy][k]))
            assert t['n']==len(gaps)
            eq(t['gap'],mean((x+y)/2 for x,y in gaps))
            assert t['both']==sum(x>0 and y>0 for x,y in gaps)
            assert t['reverse']==sum(x<0 and y<0 for x,y in gaps)
            assert t['ties']==sum(x==0 and y==0 for x,y in gaps)
    for bank,t in qa['stats'].items():
        qs=[q for q in diag if q['split']==bank] if bank in ('reverse','comp') else list(map(json.loads,(root/f'{bank}-qa.jsonl').read_text().splitlines()))
        for q in qs:assert qa['normal'][q['id']]['base']==before['rows'][q['id']]['raw']
        assert t['static']==compare(qs,{q['id']:static_answer(q['q']) for q in qs})
        for a in ARMS:
            for data,prefix in [('normal',''),('cold','zero_')]:
                if prefix+a not in t:continue
                assert compare(qs,{q['id']:qa[data][q['id']][a].split('\n')[0] for q in qs})==t[prefix+a]
    z=b['intervention']
    assert len(z['ids'])==44 and all(w not in seq for w,seq in zip(z['words'],z['chosen'],strict=True))
    for v in z['trials']:
        values=v['matrix']
        gap=[mean(row[:j]+row[j+1:44])-row[j] for j,row in enumerate(values)]
        eq(mean(gap),v['gap'])
        assert sum(x>0 for x in gap)==v['wins']
        assert sum(row[j]<min(row[:j]+row[j+1:44]) for j,row in enumerate(values))==v['top']
    subset=[qa['normal'][k]['joint'].split('\n')[0] for k in z['ids']]
    assert sum('greece' in s.lower() for s in subset)==42
    return dict(clusters=clusters,stats=qa['stats'],arms=qa['probe']['arms'],
                samples={k:qa['normal'][k]['joint'] for k in ['d0005','d0013','d0135']},
                chosen=dict(Counter(x for seq in z['chosen'] for x in seq)),
                interventions=[dict(seed=t['seed'],gap=t['gap'],top=t['top'],p=t['p'],
                support=list(map(sum,zip(*t['support'])))) for t in z['trials']])


def bench(a,b):
    t=b['retrain']
    assert t['fit']['nets']==a['fit']['trials'][0]['nets']
    assert t['pack']['sha']==b['fit']['trials']['900']['sha']
    old=get(A16/'sampling.json')
    eq(t['base_s'],old['train_s'])
    out={}
    for arm,m in b['bench']['models'].items():
        trials=[v for v in b['bench']['trials'] if v['arm']==arm]
        logs=trials[0]['logs']
        assert len(logs)==3 and len({x['sha'] for x in logs})==1
        eq(m['us'],median(x['ns'] for x in logs)/1e10)
        eq(m['train_s'],t['base_s']+(sum(t['fit']['ns'])+(t['pack']['ns'] if arm=='joint' else 0))/1e9)
        eq(m['known_s'],m['train_s']+10*m['us'])
        eq(m['ratio'],369000000/m['known_s'])
        if arm!='far':
            assert sorted(v['state'] for v in trials)==sorted(STATES)
            assert m['us']<=4.24 and m['known_s']<=36900 and m['passed']
            assert all(v['diversity']['longest']<1000 and min(v['diversity']['unique8'])>=(32768-7)/2 for v in trials)
        out[arm]=dict(**m,times=[x['ns']/1e9 for x in logs],
                      longest=max(x['diversity']['longest'] for x in trials))
    out['base']={k:old[k] for k in ('train_s','us','known_s','ratio')}
    return out


def snapshot():
    a,b=[{p.stem:get(p) for p in root.glob('*.json')} for root in (L,R)]
    for item in [*a.values(),*b.values()]:
        for k,h in item['sources'].items():assert digest(ROOT/k)==h,k
    assert a['data']['range'][0]==get(A16/'data.json')['range'][1]+1
    cpu=[{k:x[k]['cpu_ns']/1e9 for k in sorted(x)} for x in [a,b]]
    assert sum(cpu[0].values())<2400 and sum(cpu[1].values())<1800
    tables=check_docs(a,b)
    return dict(cost=bench(a,b),qa=questions(b),pairs=check_pairs(a,b,tables),summary=b['summary'],cpu=cpu)


if __name__=='__main__':
    page=(P/'report.html').read_text()
    assert snapshot()==json.loads(page.split('id="data">')[1].split('</script>')[0])
    print('PASS A17–18: frozen inputs, both corpora, paired predictions, replay, QA, interventions, cost, offline report')
