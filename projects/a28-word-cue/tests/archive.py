"""Check measurements and inline report from the repository alone."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from choice import *
from qa28 import grades

def close(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k,v in x.items():close(v,y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):close(a,b)
    elif isinstance(x,float):assert abs(x-y)<1e-10
    else:assert x==y

def validate():
    for f in R28.glob('*.json'):verify(read28(f.stem)['sources'])
    raw=rawdata()
    cases=restore('pairs')
    seg=restore('segments')
    proof=json.loads((HERE28/'tests/independent.json').read_text())
    assert proof['pairs']==len(cases)==12199
    assert len({s for pair in cases for s,*_ in pair})==2*len(cases)
    info=read28('score')
    result=read28('summary')
    assert proof['long']['trace']['predictions_sha256']==info['primary']
    for key in ('first','second'):
        assert info['logs'][key]==dict(n=proof[key]['bits'],sha=proof[key]['predictions_sha256'])
        for m,r in zip(ALL,['a26','cap','recent','cap.wrong']):
            assert abs(result['text'][key]['bpb'][m]-proof[key]['bpb'][r])<1e-10
    assert len(result['cross'])==proof['cross_copy']
    for m,r in zip(ALL,['a26','cap','recent','cap.wrong']):
        for subset,field in [('natural_long','counts'),('natural_strict','excluding_cross_copy')]:
            row=result['groups'][subset]['models'][m]
            independent=proof['long']['preference'][r][field]
            assert [row['both'],row['inverted'],row['tie']]==[independent[key] for key in ['both_right','both_wrong','both_tied']]
    for key,val in analyze(raw,cases,seg,result['cross']).items():close(val,result[key])
    for k in ('cap','recent'):assert read28('updates')['counts'][k]==read28('train')['logs'][k][:3]+[2**23]
    assert result['passed_before_speed']
    timing=read28('timing')
    assert len({v['sha'] for v in timing['rows']})==1
    assert timing['us']==sorted(v['ns'] for v in timing['rows'])[1]/timing['n']/1000<=4.24
    streams=timing['streams']+read28('stress')['streams']
    assert len(set(v['seed'] for v in streams))==10 and all(v['ok'] for v in streams)
    tables,qs=matrix(raw['fixed'])
    assert tables==read28('choice')['tables'] and qs==read28('choice')['questions']
    qa=read28('qa')
    assert grades(bank(),qa['answers'])==qa['scores']
    assert qa['answers']['base']==get('qa')['answers']['many']
    assert qa['answers']['cold']==get('qa')['answers']['cold']
    assert all(len(v.encode())==64 for k,res in qa['answers'].items() if k!='static' for v in res.values())

def snapshot():
    qa=read28('qa')
    choice=read28('choice')
    timing=read28('timing')
    streams=timing['streams']+read28('stress')['streams']
    tree=sum(load('base_tree')['log'][1:4])/1e9
    original=tree+get('full')['models']['many']['ns']/1e9
    emit=sum(v['ns'] for v in read28('emit')['logs'].values())/1e9
    update=sum(read28('train')['logs']['cap'][4:6])/1e9
    train=original+emit+update
    gen=timing['us']*10
    cost=dict(original=original,emit=emit,update=update,train=train,gen=gen,known=train+gen,
              ratio=(369000000+47100)/(train+gen),speed=4710/timing['us'],
              size=get('full')['models']['many']['size']+(1<<26)+20,
              longest=max(r['longest'] for r in streams),unique=min(r['unique_min'] for r in streams))
    info=read28('summary')
    return dict(dev=read28('dev')['bpb'],cost=cost,groups=info['groups'],ci=info['ci'],text=info['text'],
        trace=load27('trace')['metrics'],timing=timing['rows'],choice=choice['tables'],cities=choice['questions'],
        qa=qa['scores'],examples=[dict(q=q['q'],id=q['id'],a=q['answers'],
            outputs={m:v[q['id']] for m,v in qa['answers'].items()}) for g in bank().values() for q in g])

if __name__=='__main__':
    validate()
    data=snapshot()
    print(data['cost'])
    if '--verify-only' not in sys.argv:
        p=HERE28/'report.html'
        head,body=p.read_text().split('id="data">')
        old,tail=body.split('</script>',1)
        if '--embed' in sys.argv:
            old=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
            p.write_text(head+'id="data">'+old+'</script>'+tail)
        assert json.loads(old)==data
    print('PASS A28: all archived estimates, independent probability traces, updates, 44 choices, 304 QA, 10 streams')
