"""Offline integrity, paired loss and QA checks. No local experiment inputs needed."""
from math import isclose
from statistics import mean, median
import gzip, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit import HERE, RES, ROOT, digest, load, verify, SEEDS
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct


def check(x,y):
    assert isclose(x,y,abs_tol=1e-9,rel_tol=1e-10),(x,y)


def main():
    data,fit,score,novel,bench,summary=map(load,['data','fit','score','novelty','bench','summary'])
    for r in [fit,score,novel,bench,summary]:
        verify(r['sources'])
    for name,sha in [('docs.json.gz',score['docs']),('suffix.json.gz',novel['sha']),('qa.jsonl',bench['qa'])]:
        assert digest(RES/name)==sha
    assert sum(t['cpu_ns'] for t in [data,fit,score,novel,bench,summary])<1500*10**9
    page=(HERE/'report.html').read_text()
    assert json.loads(page.split('id="data">')[1].split('</script>')[0])==dict(**summary,cost=bench['models'])
    with gzip.open(RES/'docs.json.gz') as f:
        trials=json.load(f)
    with gzip.open(RES/'suffix.json.gz') as f:
        slices=json.load(f)
    assert len(trials)==12 and len(fit['trials'])==6
    for t in fit['trials']:
        assert len(t['runs'])==8 and t['seed'] in SEEDS
        for k,v in t['runs'].items():
            assert v['size']<=int(k.split('.')[1])*1024
            assert v['kib_peak']<3*1024**2
            if k.endswith('512'): assert v['size']==524288
    for group,out in summary['groups'].items():
        offset=605 if group=='fresh' else 0
        results=[r for r in trials if r['group']==group]
        assert tuple(r['seed'] for r in results)==SEEDS and out['passed']
        seen_gain=total_gain=0
        for i,t in enumerate(results):
            docs=t['counts']
            assert len(docs)==out['docs'] and sum(map(sum,docs))==out['bytes']
            near=t['loss']['near.512']
            wide=t['loss']['wide.512']
            bins=slices[str(t['seed'])][offset:offset+len(docs)]
            for b,a,c,n in zip(bins,near,wide,docs,strict=True):
                assert sum(x[0] for x in b)==sum(n)
                for j,v in enumerate([a,c]):
                    check(sum(v),sum(x[j+1] for x in b))
                seen_gain+=b[7][1]-b[7][2]
                total_gain+=sum(a)-sum(c)
            for name,idx in [('width',None),('other',1),('repeat',2)]:
                value=sum if idx is None else lambda row:row[idx]
                gain=(sum(map(value,near))-sum(map(value,wide)))/sum(map(value,docs))
                check(gain,out['tests'][name]['by_seed'][i])
                assert gain>.02
            for label,idx in [('three_four',(3,4)),('seen',[7]),('unseen',range(7))]:
                w,x,y=map(sum,zip(*(b[j] for b in bins for j in idx)))
                check((x-y)/w,out['slices'][label]['by_seed'][i])
                if label=='three_four': assert y>x
        check(seen_gain/total_gain,out['slices']['seen']['share'])
        for k,stats in out['scores'].items():
            check(mean(sum(map(sum,t['loss'][k]))/out['bytes'] for t in results),stats['bpb'])
        for k in ['width','other']:
            a=out['tests'][k]
            assert a['ci'][0]>0 and a['clean']>0 and a['wins']==6
        assert out['tests']['reverse']['gain']>0
    assert summary['audit']['max_error']<1.5e-14 and summary['audit']['segments']==240
    responses=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    assert len(responses)==108
    for k,m in bench['models'].items():
        assert fit['trials'][0]['runs'][k]['sha']==m['sha']
        assert len(m['runs'])==3 and len({r['sha'] for r in m['runs']})==1
        sec=median(r['ns'] for r in m['runs'])/1e9
        check(m['us'],sec/10)
        check(m['known_s'],sec+sum(m['train_ns'])/1e9)
        check(m['ratio'],369000000/m['known_s'])
        assert len({q['answers'][k]['answer'] for q in responses})==1
        for bank in ('base','gen'):
            sub=[r for r in responses if r['bank']==bank]
            qs=map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines())
            for item,q in zip(sub,qs,strict=True):
                a=item['answers'][k]
                assert q['id']==item['id'] and a['raw'].split('\n')[0]==a['answer']
                assert not a['hit'] and not correct(a['answer'],q['answers'])
            assert sum(r['overlap16'] for r in sub)==summary['qa'][bank]['overlap']
            assert sum(r['frequency']<20 for r in sub)==summary['qa'][bank]['rare']
    print('PASS: 48 checkpoints, 12 seed/group pairs, two history partitions, 324 responses, benchmark and HTML')


if __name__=='__main__':
    main()
