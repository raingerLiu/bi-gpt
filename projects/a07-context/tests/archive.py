"""Verify saved hashes, raw paired losses, QA, costs and offline snapshot. No runtime data."""
from collections import Counter
from math import isclose
from statistics import mean, median
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import HERE, ROOT, RES, PREV, ORDER, digest, sources

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct


def load(k):
    return json.loads((RES/(k+'.json')).read_text())


def check(a,b):
    assert isclose(a,b,rel_tol=1e-11,abs_tol=1e-11),(a,b)


def main():
    matrix,summary,cost,text,cap=map(load,['matrix','summary','cost','text','capacity'])
    h=digest(RES/'matrix.json')
    assert h==cost['matrix']==text['matrix']==cap['matrix']
    assert sources()==matrix['sources'] and tuple(matrix['order'])==ORDER
    for k,v in summary['sources'].items():
        assert digest(HERE/k)==v,k
    for trial,script in [(cap,'capacity.py'),(text,'generate.py'),(cost,'cost.py')]:
        assert digest(HERE/script)==trial['script']
    assert cap['source']==digest(HERE/'tests/cap.cpp')
    page=(HERE/'report.html').read_text()
    data=json.loads(page.split('id="data">',1)[1].split('</script>',1)[0])
    assert data['cost']==text['runs']
    a06={t['seed']:t['runs']['bit-256'] for t in json.loads((PREV/'results/matrix.json').read_text())['trials']}
    extra={r['seed']:r for r in cap['trials']}
    assert len(extra)==len(matrix['trials'])==32
    for g,info in summary['groups'].items():
        trials=[t for t in matrix['trials'] if t['group']==g]
        assert len(trials)==info['n']
        html=data['groups'][g].copy()
        assert html.pop('cap')==cap['groups'][g]
        check(html.pop('kib'),mean(t['runs']['match']['size']/1024 for t in trials))
        assert html==info
        rows=[]
        for t in trials:
            ex=extra[t['seed']]
            assert ex['bytes']==t['runs']['match']['size']==t['runs']['local']['size']<=131072
            assert all(r['size']<=131072 and min(r['ns'])>=0 for r in t['runs'].values())
            assert len(set(t['ids']))==4 and t['ids'][0]==t['seed']
            for (n,b,*_),r,(n2,_) in zip(a06[t['seed']]['docs'],t['docs'],ex['docs'],strict=True):
                assert n==r[0]==n2
                check(b,r[1])
            assert sum(r[0] for r in t['docs'])==info['size']
            row={k:sum(r[j+1] for r in t['docs'])/info['size'] for j,k in enumerate(ORDER)}
            row['cap']=sum(r[1] for r in ex['docs'])/info['size']
            check(row['cap'],ex['bpb'])
            assert row['more']<row['cap']<row['match']<min(row['local'],row['cut8'],row['rotate'])
            rows.append(row)
        for arm,v in info['models'].items():
            check(v['bpb'],mean(r[arm] for r in rows))
            check(v['delta'],mean(r[arm]-r['match'] for r in rows))
            assert v['wins']==sum(r[arm]>r['match'] for r in rows)
        check(cap['groups'][g]['bpb'],mean(r['cap'] for r in rows))
        check(cap['groups'][g]['gain'],mean(r['match']-r['cap'] for r in rows))
        bins=info['by_length']
        check(sum(b['coverage'] for b in bins),1)
        check(sum(b['gain_bpb'] for b in bins),info['models']['local']['delta'])
        assert sum(b['coverage'] for b in bins[4:])<.02
        assert sum(b['gain_bpb'] for b in bins[4:])>.5*info['models']['local']['delta']
        assert not info['pass_gate'] and info['models']['local']['delta']<.03
    for _,v in summary['audit'].items():
        seed=next(t for t in matrix['trials'] if t['group']==v['group'])
        assert seed['runs']['match']['sha']==v['checkpoint_sha256']
    assert summary['checks']==15 and summary['max_bpb_error']<1.3e-13
    r=summary['audit']['600']['recomputed_gates']
    assert r['parameters']==192 and r['enabled']==66 and not r['float_differences'] and not r['ideal_q18_differences']
    for key,r in text['runs'].items():
        arm=matrix['trials'][0]['runs'][key]
        assert arm['sha']==r['sha'] and len({t['sha'] for t in r['times']})==1
        check(r['us'],median(t['ns'] for t in r['times'])/text['n']/1000)
        check(r['known_s'],sum(arm['ns'])/1e9+r['us']*10)
        check(r['ratio'],369000000/r['known_s'])
    diff=[]
    for p in cost['pairs']:
        for r in p.values():
            assert sum(r['train'])+r['generate']==r['known']
        diff.append((p['match']['known']-p['more']['known'])/1e9)
    assert min(diff)>0 and len(diff)==8
    check(median(diff),cost['median_delta'])
    delay={(k,int(m),int(w)):int(h) for k,m,w,h,*_ in map(str.split,(RES/'delay.txt').read_text().splitlines())}
    assert len(delay)==18 and delay['assoc',2,32]==delay['lag',1,32]==4096
    assert delay['assoc',2,8]==13 and max(v for k,v in delay.items() if k[0]=='noise')==19
    pairs=[]
    for bank in ('base','gen'):
        answers=list(map(json.loads,(RES/f'{bank}.jsonl').read_text().splitlines()))
        questions=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
        for a,q in zip(answers,questions,strict=True):
            assert a['id']==q['id'] and a['answer']==a['raw'].split('\n')[0]
            assert not correct(a['answer'],q['answers']) and not a['correct']
            pairs.append([a['id'],q['q'],a['answer']])
        assert len(set(a['answer'] for a in answers))==text['qa'][bank]['distinct']
    assert pairs==data['qa'] and Counter(x[2] for x in pairs).most_common(1)[0][1]==94
    print('OK: 32 seeds, 160 models, 8 cost pairs, 15 score audits, 108 answers and HTML snapshot')


if __name__=='__main__':
    main()
