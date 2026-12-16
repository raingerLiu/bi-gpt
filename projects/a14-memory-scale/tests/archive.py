"""Read the checked-in documents and rederive comparisons without trained weights."""
from pathlib import Path
from math import isclose
from statistics import mean, median
import gzip, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import A11,HERE,ROOT,RES,SEEDS,OLD,load,verify,digest
from prepare import AUDIT,A13
from score import SPECS,ARMS
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer
sys.path.insert(0,str(A11/'tests'))
from prompts import generate

FILES=['data','fit','labels','label-check','score','summary','bench','recall','zero']


def lines(p):
    return list(map(json.loads,p.read_text().splitlines()))


def eq(a,b):
    assert isclose(a,b,abs_tol=1e-10),(a,b)


def snapshot():
    results={k:load(k) for k in FILES}
    questions=lines(RES/'qa.jsonl')
    return dict(summary=results['summary'],bench=results['bench'],counts=results['recall']['counts'],
                cold={k:v['audit'] for k,v in results['zero']['banks'].items()},
                overlap=sum(q['overlap16'] for q in questions),
                rare=sum(q['frequency']<20 for q in questions),
                cpu={k:v['cpu_ns']/1e9 for k,v in results.items()})


def text_check(records,labels,g,name):
    sub=[t for t in records if t['group']==name]
    assert [t['seed'] for t in sub]==list(SEEDS)
    keys={f'{m}.{c}' for m,c in SPECS}
    parts={'all':range(10),'start':[8,9],'old_seen':[2,3],'old_unseen':[0,1,4,5,6,7],
           'newly_seen':[4,5,6,7],'still_unseen':[0,1],'match':range(1,10,2),'no_match':range(0,10,2)}
    stats={}
    for t in sub:
        tag=labels[t['seed'],name]
        assert t['overlap']==tag['overlap'] and set(t['scores'])==keys
        counts=t['counts']
        assert len(counts)==g['docs'] and sum(map(sum,counts))==g['size']
        assert [sum(sum(r[i:i+2]) for r in counts) for i in range(0,10,2)]==tag['counts']
        for n,h in zip(counts,t['hits'],strict=True):
            assert not any(h[::2]) and len(n)==len(h)==10 and sum(n[8:])==min(7,sum(n))
            assert all(0<=v<=w for v,w in zip(h,n))
        for key,arms in t['scores'].items():
            for a,b,c in zip(arms['on'],arms['off'],arms['single'],strict=True):
                assert len(a)==len(c)==10 and len(b)==5
                b[:]=[v for pair in zip(a[::2],b) for v in pair]
            for label,ids in parts.items():
                n=sum(sum(r[i] for i in ids) for r in counts)
                scores={k:sum(sum(r[i] for i in ids) for r in arms[k]) for k in ARMS}
                stats.setdefault((key,label),[]).append(dict(fraction=n/g['size'],
                    residual=scores['on']/g['size'],memory=(scores['off']-scores['on'])/n,
                    **{k:v/n for k,v in scores.items()}))
    for (key,label),vals in stats.items():
        for k in vals[0]:
            eq(mean(x[k] for x in vals),g['models'][key]['parts'][label][k])
    for test,res in g['tests'].items():
        runs=[]
        for t in sub:
            weights=list(map(sum,t['counts']))
            if test=='resource':
                a,b=[t['scores']['64.8192'][k] for k in ('single','on')]
            else:
                a,b=[t['scores'][res[k]]['on'] for k in ('before','after')]
            diff=[sum(x)-sum(y) for x,y in zip(a,b,strict=True)]
            assert len(diff)==len(weights)
            def weighted(drop):
                return sum(x for j,x in enumerate(diff) if j not in drop)/sum(
                    w for j,w in enumerate(weights) if j not in drop)
            runs.append(dict(mean=weighted(set()),trim=weighted({weights.index(max(weights))}),
                             macro=mean(x/w for x,w in zip(diff,weights)),clean=weighted(set(t['overlap']))))
        for k in runs[0]:
            eq(mean(r[k] for r in runs),res[k])
        for run,x in zip(runs,res['by_seed'],strict=True):eq(run['mean'],x)
        assert sum(r['mean']>0 for r in runs)==res['wins']


def questions(bench,rec,zero):
    assert digest(RES/'qa.jsonl')==bench['qa'] and digest(RES/'pairs.jsonl')==rec['sha']
    qa=lines(RES/'qa.jsonl')
    assert len(qa)==108
    for bank in ('base','gen'):
        qs=lines(ROOT/f'shared/datasets/{bank}-qa.jsonl')
        for k in ('on','single'):
            resp={r['id']:r['answers'][k]['raw'].split('\n')[0] for r in qa if r['bank']==bank}
            assert compare(qs,resp)==bench['audit'][bank][k]
        assert compare(qs,{q['id']:static_answer(q['q']) for q in qs})==bench['audit'][bank]['static']
        cold=zero['banks'][bank]
        assert compare(qs,{i:x.split('\n')[0] for i,x in cold['raw'].items()})==cold['audit']
    pairs=lines(RES/'pairs.jsonl')
    for p,q in zip(pairs,generate(),strict=True):
        assert all(p[k]==q[k] for k in p if k!='results')
    for form,table in rec['counts'].items():
        for row in table:
            sub=[r for r in pairs if row['band'] in (None,r['band'])]
            assert len(sub)==row['pairs']
            for arm in ('read','off','near','mid'):
                joint=changed=hits=0
                for p in sub:
                    vals=[bytes.fromhex(a['output'][arm]) for a in p['results'][form]]
                    gold=list(map(str.encode,p['answers']))
                    hits+=sum(x==y for x,y in zip(vals,gold,strict=True))
                    joint+=vals==gold
                    changed+=vals[0]!=vals[1]
                assert row[arm]==dict(both=joint,correct=hits,changed=changed)


def main():
    data,fit,labels,check,score,summary,bench,rec,zero=files=list(map(load,FILES))
    for r in files[1:]:verify(r['sources'])
    assert sum(r['cpu_ns'] for r in files)<3000*10**9
    assert digest(HERE/'prepare.py')==data['script'] and digest(AUDIT)==data['audit']
    assert data['old']==digest(OLD/'results/data.json') and data['plan']==digest(HERE/'PLAN.md')
    assert data['range'][0]==json.loads((A13/'results/data.json').read_text())['range'][1]+1
    assert check['docs']==66 and check['bytes']==849811 and len(data['verified'])==8
    models={(t['seed'],t['mb']):t['runs'] for t in fit['trials']}
    def prior(p):
        return {r['seed']:r for r in json.loads((p/'results/fit.json').read_text())['trials']}
    old,gate=prior(OLD),prior(A11)
    for s in SEEDS:
        a=models[s,8]['512']
        assert a['tree']['sha']==old[s]['wide']['sha'] and a['gate']['sha']==gate[s]['sha']
        assert a['single']['sha']==old[s]['full']['sha']
        for m,c in SPECS:
            r=models[s,m][str(c)]
            assert max(x['peak'] for x in r.values())<=6*1024**2
            assert r['tree']['size']<=1024*c and r['single']['size']<=(132+c)*1024
            assert r['gate']['size']+r['gate']['state']<=132*1024
    path=RES/'docs.json.gz'
    assert digest(path)==score['sha']
    records=json.loads(gzip.decompress(path.read_bytes()))
    for name,g in summary['groups'].items():
        assert all(data['groups'][name][k]==g[k] for k in ('docs','size'))
        text_check(records,{(r['seed'],r['group']):r for r in labels['trials']},g,name)
    gaps=[]
    for item in summary['audit']['samples']:
        r=next(t for t in records if t['seed']==item['seed'] and t['group']==item['group'])
        key=item['model'].split('.',1)[1]
        i=item['index']
        assert sum(r['counts'][i])==item['bytes'] and sum(r['hits'][i])==item['hits']
        for arm in ARMS:gaps.append(abs(sum(r['scores'][key][arm][i])-item[arm])/item['bytes'])
    assert len(gaps)==72 and max(gaps)<1e-9
    assert bench['n']==10**7 and bench['seed']==900
    for k,b in bench['models'].items():
        for role,w in b['train'].items():assert w['sha']==models[900,64]['8192'][role]['sha']
        assert len(b['runs'])==3 and len(set(r['sha'] for r in b['runs']))==1
        eq(b['us'],median(r['ns'] for r in b['runs'])/1e10)
        eq(b['train_s'],sum(sum(w['ns']) for w in b['train'].values())/1e9)
        eq(b['known_s'],b['train_s']+10*b['us'])
        eq(b['ratio'],369000000/b['known_s'])
    for name,limit in [('overall',.08),('resource',.05)]:
        h=summary['groups']['hold']['tests'][name]
        assert h['mean']>=limit and h['wins']==4 and h['ci'][0]>0
        for g in summary['groups'].values():
            assert min(g['tests'][name][k] for k in ('mean','macro','trim','clean'))>0
    b=bench['models']['on']
    d=b['diversity']
    assert min(d['unique8'])>=(32768-7)/2 and d['longest']<1000 and d['ok']
    assert b['us']<=4.24 and b['known_s']<=36900 and summary['quality_gain_passed']
    questions(bench,rec,zero)
    page=json.loads((HERE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
    assert page==snapshot()
    print('PASS: 4 training pools, 9 sizes, 3 arms, 72 replays, QA, 384 pairs, cost and HTML')


if __name__=='__main__':
    main()
