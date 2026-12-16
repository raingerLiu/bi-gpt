"""Check the saved study without a local corpus or trained checkpoints."""
import gzip, json, sys
from math import isclose
from statistics import mean, median
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import RES, ROOT, OLD, SEEDS, HERE, verify, digest, load
from prepare import AUDIT
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer


def equal(x,y):
    assert isclose(x,y,abs_tol=1e-9,rel_tol=1e-9),(x,y)


def main():
    records=[load(k) for k in ('data','fit','score','recall','bench','controls','strong','summary','spans')]
    data,fit,score,rec,bench,controls,strong,summary,spans=records
    for r in records[1:]: verify(r['sources'])
    assert data['audit']==digest(AUDIT) and data['script']==digest(HERE/'prepare.py')
    assert data['old']==digest(OLD/'results/data.json') and data['plan']==digest(HERE/'PLAN.md')
    assert data['range'][0]==json.loads((HERE.parent/'a10-byte-features/results/data.json').read_text())['range'][1]+1
    assert sum(r['cpu_ns'] for r in records)<1500*10**9
    assert digest(RES/'pairs.jsonl')==rec['sha'] and digest(RES/'qa.jsonl')==bench['qa']
    def unpack(name,sha):
        p=RES/(name+'.json.gz')
        assert digest(p)==sha
        return json.loads(gzip.decompress(p.read_bytes()))
    raw=unpack('docs',score['sha'])
    maxcopy=unpack('strong',strong['sha'])
    match=unpack('spans',spans['sha'])
    assert tuple(t['seed'] for t in raw)==SEEDS
    for t,r,c,s in zip(raw,fit['trials'],maxcopy,match,strict=True):
        assert t['seed']==r['seed']==c['seed']==s['seed']
        assert r['fixed']==r['costs'].index(min(r['costs']))
        assert r['state']+r['reader']+512*1024+15360==summary['bytes']<=644*1024
        for (hit,p,b),strength,bylen in zip(t['docs'],c['bits'],s['docs'],strict=True):
            assert sum(a[0] for a in p)==sum(a[0] for a in b)==sum(a[0] for a in bylen)
            equal(sum(a[1]-a[8] for a in p),sum(a[2] for a in b))
            equal(sum(a[3] for a in p),sum(a[2] for a in bylen))
            equal(sum(a[8] for a in p),sum(a[3] for a in bylen))
            for a,v in zip(p,strength,strict=True): a.append(v)
    arms=score['arms']+['strong']
    for name,g in summary['groups'].items():
        selected=[t['docs'] for t in raw if t['group']==name]
        assert len(selected)==6
        for docs in selected:
            assert len(docs)==g['docs']
            assert sum(a[0] for _,p,_ in docs for a in p)==g['size']
        for part,idx in [('all',[0,1,2]),('unseen',[0]),('seen',[1]),('start',[2])]:
            result=g['parts'][part]
            totals=[]
            clean=[]
            for docs in selected:
                for drop,store in ((False,totals),(True,clean)):
                    n,*loss=map(sum,zip(*(p[i] for flag,p,_ in docs if not (flag and drop) for i in idx)))
                    store.append({k:v/n for k,v in zip(arms,loss,strict=True)})
            for k,v in result['models'].items():
                equal(v,mean(t[k] for t in totals))
            for k,comp in result['comparisons'].items():
                diff=[t[k]-t['read'] for t in totals]
                assert comp['wins']==sum(x>0 for x in diff)
                equal(comp['mean'],mean(diff))
                equal(comp['clean'],mean(t[k]-t['read'] for t in clean))
                for x,y in zip(comp['by_seed'],diff,strict=True):equal(x,y)
        equal(sum(x['contribution'] for x in spans['groups'][name]['bins']),g['parts']['all']['comparisons']['full']['mean'])
        for test in summary['tests']:
            x=g['parts']['all']['comparisons'][test['control']]
            assert min(x[k] for k in ('clean','macro','trim','mean'))>0
            if name=='hold':assert x['wins']>=5 and x['ci'][0]>0 and x['mean']>=test['threshold']
    assert summary['text_passed'] and summary['sampling_passed']
    assert summary['audit']['checks']==40 and summary['audit']['max_bpb']<4e-12
    pairs=list(map(json.loads,(RES/'pairs.jsonl').read_text().splitlines()))
    assert len(pairs)==384
    for form in ('query','paraphrase'):
        for row in rec['counts'][form]:
            sub=[t for t in pairs if row['band'] is None or t['band']==row['band']]
            assert len(sub)==row['pairs']
            for key in ('off','near','mid','read'):
                outputs=[[bytes.fromhex(z['output'][key]) for z in a['results'][form]] for a in sub]
                hits=[[s.encode()==t for s,t in zip(q['answers'],p,strict=True)] for q,p in zip(sub,outputs,strict=True)]
                assert row[key]==dict(correct=sum(map(sum,hits)),both=sum(map(all,hits)),changed=sum(a!=b for a,b in outputs))
    assert controls['controls']['strong']['outputs']==[[v['output']['read'] for v in item['results']['query']] for item in pairs]
    for r in controls['controls'].values():
        assert r['changed']==sum(a!=b for a,b in r['outputs'])
        assert r['both']==sum([x.encode().hex() for x in item['answers']]==out for item,out in zip(pairs,r['outputs'],strict=True))
    assert rec['counts']['query'][-1]['read']['both']==370 and rec['counts']['paraphrase'][-1]['read']['both']==0
    seed=SEEDS.index(bench['seed'])
    prior=json.loads((OLD/'results/fit.json').read_text())['trials'][seed]
    for key,m in bench['models'].items():
        for k,t in m['train'].items():
            ref=fit['trials'][seed] if k=='gate' else prior[k]
            assert t['sha']==ref['sha']
        equal(m['train_s'],sum(sum(t['ns']) for t in m['train'].values())/1e9)
        assert len(m['runs'])==3 and len({r['sha'] for r in m['runs']})==1
        equal(m['us'],median(r['ns'] for r in m['runs'])/1e10)
        equal(m['known_s'],m['train_s']+10*m['us'])
        equal(m['ratio'],369000000/m['known_s'])
        d=m['diversity']
        assert len(d['unique8'])==306 and min(d['unique8'])>=16381 and d['longest']<1000
    qa=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    for bank in ('base','gen'):
        qs=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
        audit=bench['audit'][bank]
        for key in ('read','full'):
            vals={q['id']:q['answers'][key]['answer'] for q in qa if q['bank']==bank}
            assert compare(qs,vals)==audit[key]
        assert compare(qs,{q['id']:static_answer(q['q']) for q in qs})==audit['static']
        z=controls['zero']['qa'][bank]
        assert compare(qs,{k:v.split('\n')[0] for k,v in z['raw'].items()})==z['audit']
    page=(HERE/'report.html').read_text()
    embedded=json.loads(page.split('id="data">')[1].split('</script>')[0])
    assert embedded==dict(**summary,spans=spans['groups'],pairs=pairs,recall=rec['counts'],models=bench['models'])
    print('PASS: 12 training pools, 9 arms, 384 pairs, 2 QA banks, model costs and offline snapshot')


if __name__=='__main__':
    main()
