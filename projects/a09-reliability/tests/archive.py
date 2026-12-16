"""Recompute reported comparisons from versioned per-document records, without training data."""
from pathlib import Path
from math import isclose
from statistics import mean, median
import gzip, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import HERE, OLD, ROOT, RES, DEV, SEEDS, load, verify, digest
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct

PARTS={'all':range(5),'risk':[1],'unseen':[0,1,2],'seen':[3],'other':[0,2],
       'rebin_risk':[6],'rebin_unseen':[5,6,7],'rebin_seen':[8],'start':[4]}


def equal(a,b):
    assert isclose(a,b,rel_tol=1e-9,abs_tol=1e-9),(a,b)


def main():
    data,fit,gates,score,bench,summary=map(load,['data','fit','gates','score','bench','summary'])
    for r in [fit,gates,score,bench,summary]:
        verify(r['sources'])
    assert sum(r['cpu_ns'] for r in (data,fit,gates,score,bench,summary))<1500*10**9
    assert data['script']==digest(HERE/'prepare.py')
    assert data['a08']==digest(OLD/'results/data.json')
    assert digest(RES/'docs.json.gz')==score['docs']
    assert digest(RES/'qa.jsonl')==bench['qa']
    embedded=json.loads((HERE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
    assert embedded==dict(**summary,bench=bench['models'])
    rows=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    assert tuple(t['seed'] for t in rows)==SEEDS
    earlier=json.loads((OLD/'results/novelty.json').read_text())
    assert earlier['sha']==digest(OLD/'results/suffix.json.gz')
    previous=json.loads(gzip.decompress((OLD/'results/suffix.json.gz').read_bytes()))
    last=max(r['last'] for r in json.loads((OLD/'results/data.json').read_text())['seeds'].values())
    for r,t,g in zip(rows,fit['trials'],gates['trials'],strict=True):
        s=r['seed']
        assert s==t['seed']==g['seed']
        meta=data['seeds'][str(s)]
        for name in (['cal_range'] if s in DEV else ['base_range','cal_range']):
            lo,hi=meta[name]
            assert lo==last+1 and hi>=lo
            last=hi
        assert t['short']['size']+t['wide']['size']+4096==g['size']==t['full']['size']==t['single']['size']==644*1024
        assert g['fixed']==g['q18'].index(min(g['q18']))
        assert r['group']==('dev' if s in DEV else 'hold')
        for i,(hit,bins) in enumerate(r['docs']):
            assert hit in (0,1) and len(bins)==10
            assert all(sum(x[10:])==8*x[0] for x in bins)
            for j in range(20):
                equal(sum(b[j] for b in bins[:5]),sum(b[j] for b in bins[5:]))
            if s in DEV:
                # Verify both the risk labels and long-tree loss against the
                # archived nine-way A08 partition, before any aggregation.
                old=previous[str(s)][i]
                for b,indices in zip(bins,((0,1,2),(3,4),(5,6),(7,),(8,))):
                    assert b[0]==sum(old[k][0] for k in indices)
                    equal(b[2],sum(old[k][2] for k in indices))
    assert last+1==data['hold_range'][0]
    for group,result in summary['groups'].items():
        items=[r for r in rows if r['group']==group]
        assert len(items)==6 and result['docs']==len(items[0]['docs'])
        for label,indices in PARTS.items():
            p=result['parts'][label]
            values=[]
            for r in items:
                full,clean=([0.0]*20 for i in range(2))
                for hit,bins in r['docs']:
                    for j in indices:
                        for k,v in enumerate(bins[j]):
                            full[k]+=v
                            if not hit: clean[k]+=v
                values.append((full,clean))
            equal(p['fraction'],sum(x[0] for x,_ in values)/(6*result['size']))
            for i,key in enumerate(score['arms'],1):
                equal(p['models'][key],mean(x[i]/x[0] for x,_ in values))
            for pair,v in p['comparisons'].items():
                a,b=[1+score['arms'].index(k) for k in pair.split('-')]
                equal(v['clean'],mean((x[a]-x[b])/x[0] for _,x in values))
                equal(v['contribution'],mean(x[a]-x[b] for x,_ in values)/result['size'])
                deltas=[(x[a]-x[b])/x[0] for x,_ in values]
                for x,y in zip(deltas,v['by_seed'],strict=True): equal(x,y)
                equal(mean(deltas),v['gain'])
                assert sum(x>0 for x in deltas)==v['wins']
        c=lambda k:result['parts'][k]['comparisons']['full-gate']
        equal(c('all')['gain'],sum(c(k)['contribution'] for k in ['seen','risk','other','start']))
        assert c('risk')['wins']==6 and c('all')['wins']==0 and c('all')['ci'][1]<0
    assert [t['passed'] for t in summary['tests']]==[True,True,False,True] and not summary['passed']
    assert summary['audit']['refit']['mismatches']==0 and summary['audit']['checks']==32
    assert summary['audit']['max_gap']<6e-14 and summary['audit']['baseline']==7260
    seed=SEEDS.index(bench['seed'])
    qa=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    assert len(qa)==108
    for key,m in bench['models'].items():
        for arm,rec in m['train'].items():
            original=gates['trials'][seed] if arm=='gate' else fit['trials'][seed]['short' if arm=='near' else arm]
            assert original['sha']==rec['sha']
        train=sum(sum(v['ns']) for v in m['train'].values())/1e9
        assert len(m['runs'])==3 and len({r['sha'] for r in m['runs']})==1
        elapsed=median(v['ns'] for v in m['runs'])/1e9
        equal(m['train_s'],train)
        equal(m['known_s'],train+elapsed)
        equal(m['us'],elapsed/10)
        equal(m['ratio'],369000000/m['known_s'])
        assert len({x['answers'][key]['answer'] for x in qa})==1
        for bank in ('base','gen'):
            qbank=map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines())
            sub=[x for x in qa if x['bank']==bank]
            for q,r in zip(qbank,sub,strict=True):
                ans=r['answers'][key]
                assert q['id']==r['id'] and ans['raw'].split('\n')[0]==ans['answer']
                assert not ans['hit'] and not correct(ans['answer'],q['answers'])
            assert summary['qa'][bank]['overlap']==sum(x['overlap16'] for x in sub)
            assert summary['qa'][bank]['rare']==sum(x['frequency']<20 for x in sub)
    print('PASS: 12 pools, nine arms, 8/9 MiB partitions, archived A08 strata, timings, 216 QA responses and HTML')


if __name__=='__main__':
    main()
