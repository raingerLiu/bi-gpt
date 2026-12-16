"""Verify A26 output, independent replays and the report with no private corpus."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from probe import analyze,ARMS,POOLS
from compare import analyze as small_analyze
from qa import bank,grades
from lab import *

def readgz(name,sha):
    p=RES/(name+'.gz')
    assert digest(p)==sha
    return json.loads(gzip.decompress(p.read_bytes()))

def assert_close(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:assert_close(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):assert_close(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-8
    else:assert a==b

def validate():
    for f in RES.glob('*.json'):verify(get(f.stem)['sources'])
    setup=get('setup')
    extra=readgz('extra',setup['sha'])
    independent=json.loads((HERE/'tests/independent.json').read_text())
    assert not independent['source_overlap'] and not independent['segment_overlap']
    assert independent['extra_sha256']==setup['files']['extra']
    assert independent['tree.512_sha256']==load('small_tree')['files']['tree.512']
    for k in ('one','many'):
        assert all(v['differences']==0 for v in independent['gates'][k])
        assert [v['events'] for v in independent['gates'][k]]==setup['logs'][k][:3]
    small=get('small')
    raw=readgz('small',small['sha'])
    for orig,a,b in zip(extra,raw,independent['rows'],strict=True):
        assert orig[:2]==b[:2] and b[2]==orig[3] and a[10]==b[8]
        for i in range(1,5):
            assert abs(a[i]+a[5+i]+a[10+i]-b[3+i])<1e-5 and abs(a[10+i]-b[9+i])<1e-5
    for k,v in small_analyze(extra,raw).items():assert_close(v,small[k])
    probe=get('probe')
    independent=json.loads((HERE/'tests/complete.json').read_text())
    full=get('full')
    equal=get('equal')
    for k,h in independent['inputs'].items():
        proj,file=k.split('/',1)
        ref=load('base_tree')['files']|load('data')['files'] if proj=='a25' else full['files']|equal['files']
        assert ref[file]==h
    data=readgz('full',probe['sha'])
    for key in POOLS:
        for mode in ARMS:
            assert probe['files'][mode+'/'+key+'.q16']==independent[key]['summary'][mode]['observed_sha256']
        for a,b in zip(data[key],independent[key]['rows'],strict=True):
            assert sum(a[::4])==b[0] and a[8]==b[1]
            for j in range(3):
                assert abs(sum(a[1+j::4])-b[4+j])<1e-5 and abs(a[9+j]-b[7+j])<1e-5
    stats,passed=analyze(data)
    assert_close(stats,probe['summary'])
    assert passed==probe['passed'] and passed
    qa=get('qa')
    assert grades(bank(),qa['answers'])==qa['stats']
    assert not any(v['overlap'] for k,v in qa['coverage'].items() if k[0] in 'bg')
    assert all(len(answer.encode())==64 for k,d in qa['answers'].items() if k!='static' for answer in d.values())
    for name in ('main','control','short'):
        b=get('bench_'+name)
        for m,v in b['models'].items():
            assert len({r[2] for r in v['logs']})==1
            assert sorted(r[0] for r in v['logs'])[1]/b['n']/1000==v['us']
    assert len(get('stress')['rows'])==9

def snapshot():
    qa=get('qa')
    versions=get('full')['models']|{'one':get('equal')}
    tree=sum(load('base_tree')['log'][1:4])/1e9
    bench=get('bench_main')['models']|get('bench_control')['models']
    rep=get('replicate')['logs']
    costs={}
    for m in ARMS:
        train=tree+versions[m]['ns']/1e9
        gen=10*bench[m]['us']
        costs[m]=dict(train=train,gen=gen,total=train+gen,ratio=(369000000+47100)/(train+gen),size=versions[m]['size'],
                      speed=bench[m]['us'],runs=[v[0] for v in bench[m]['logs']],serial=rep[m],longest=bench[m]['longest'])
    groups=get('probe')['summary']
    scope={k:{p:v['groups'] for p,v in a.items()} for k,a in groups.items()}
    total=load('base_tree')['cumulative_ns']+sum(load(k)['cpu_ns'] for k in ['data','gates','pilot','diagnose'])
    total+=sum(get(p.stem)['cpu_ns'] for p in RES.glob('*.json'))
    proof=sum(json.loads((d/'tests/independent.json').read_text())['total_cpu_ns'] for d in (A,HERE))
    proof+=json.loads((HERE/'tests/complete.json').read_text())['cpu_ns']
    cases=[]
    for group,qs in bank().items():
        for q in qs:
            key=q['id']
            cases.append(dict(group=group,id=key,q=q['q'],a=q['answers'],coverage=qa['coverage'][key],
                         outputs={m:v[key] for m,v in qa['answers'].items()}))
    return dict(groups=scope,cost=costs,cases=cases,qa=qa['stats'],accounted=total,proof=proof)

if __name__=='__main__':
    validate()
    if '--verify-only' in sys.argv:
        print('PASS independent replays and scoring')
        sys.exit()
    p=HERE/'report.html'
    snapshot_data=snapshot()
    head,body=p.read_text().split('id="data">')
    old,tail=body.split('</script>',1)
    if '--embed' in sys.argv:
        old=json.dumps(snapshot_data,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
        p.write_text(head+'id="data">'+old+'</script>'+tail)
    assert json.loads(old)==snapshot_data
    print('PASS A26 gates, 1536 sources, six bit traces, paired resampling, 304 QA, speed and offline page')
