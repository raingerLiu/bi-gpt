"""Offline integrity, document comparisons, scoring controls and report snapshot."""
from pathlib import Path
import gzip, json, sys
from math import isclose
from statistics import mean, median
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import RES, ROOT, HERE, OLD, TRAIN, SEEDS, ARMS, CAPS, verify, load, digest
from prepare import AUDIT
sys.path.insert(0,str(ROOT/'shared/evaluation'))
sys.path.insert(0,str(ROOT/'shared/baseline'))
from answer_audit import compare
from static_table import static_answer


def check(a,b):
    assert isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),(a,b)


def verify_qa(audit,bench):
    assert digest(RES/'qa.jsonl')==bench['qa']
    records=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    scores={}
    for bank in ('base','gen'):
        questions=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
        qa=[x for x in records if x['bank']==bank]
        assert len(qa)==len(questions)
        answers={}
        for k in ARMS:
            answers[k]={a['id']:a['answers'][k]['answer'] for a in qa}
            assert all(a['answers'][k]['raw'].split('\n')[0]==answers[k][a['id']] for a in qa)
        answers['constant']={q['id']:answers['shared'][questions[0]['id']] for q in questions}
        answers['static']={q['id']:static_answer(q['q']) for q in questions}
        answers['gpt2']={r['id']:r['answer'] for r in map(json.loads,
                        (ROOT/f'shared/baseline/{bank}-qa.gpt2.resp.jsonl').read_text().splitlines())}
        answers['unrelated']={k:s.split('\n')[0] for k,s in audit['banks'][bank]['control_raw'].items()}
        scores[bank]={}
        for k,values in answers.items():
            a=compare(questions,values)
            assert a==audit['banks'][bank]['models'][k]
            scores[bank][k]=[len(a['substring']),len(a['bounded'])]
            if k in ARMS:
                assert a['distinct']==1 and all(x['answers'][k]['hit']==(x['id'] in a['substring']) for x in qa)
        assert scores[bank]['constant']==scores[bank]['shared']==[1,0]
        assert scores[bank]['unrelated']==[0,0]
    assert compare([dict(id='g',q='?',answers=['au'])],{'g':'AU.'})['bounded']==['g']
    return scores


def main():
    items=[load(k) for k in ('data','fit','score','diagnostic','bench','summary','qa-audit')]
    data,fit,score,extra,bench,summary,audit=items
    for r in items[1:]: verify(r['sources'])
    assert sum(r['cpu_ns'] for r in items)<1800*10**9
    assert data['plan']==digest(HERE/'PLAN.md') and data['script']==digest(HERE/'prepare.py')
    assert data['audit']==digest(AUDIT) and data['old']==digest(OLD/'results/data.json')
    old=json.loads((OLD/'results/data.json').read_text())
    assert data['range'][0]==old['hold_range'][1]+1
    previous={t['seed']:t for t in json.loads((OLD/'results/fit.json').read_text())['trials']}
    assert digest(RES/'docs.json.gz')==score['docs'] and digest(RES/'extra.json.gz')==extra['sha']
    trials=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    ablate=json.loads(gzip.decompress((RES/'extra.json.gz').read_bytes()))
    assert len(trials)==12 and tuple(t['seed'] for t in trials)==SEEDS
    books={}
    for t,a,r,d in zip(trials,ablate,fit['trials'],extra['trials'],strict=True):
        s=t['seed']
        assert s==r['seed']==a['seed']==d['seed']
        assert data['pools'][str(s)]==old['seeds'][str(s)]['all']
        assert r['runs']['raw.644']['sha']==previous[s]['full']['sha']
        books[str(s)]=r['books']
        x,y=[bytes.fromhex(r['books'][k]) for k in ('shared','shuffle')]
        assert not x[0] and len(x)==256 and sorted(x)==sorted(y) and x!=y
        assert bytes.fromhex(d['runs']['root']['book'])==bytes(v&1 for v in x)
        for arm in ARMS:
            for cap in CAPS:
                k=f'{arm}.{cap}'
                assert r['runs'][k]['size']==cap*1024
                st=t['stats'][k]
                assert sum(st['ops'])==sum(map(sum,st['depth']))
                assert bool(sum(st['reads'][64:]))==(arm!='raw')
        t['loss'].update(a['loss'])
    parts={'all':range(5),'unseen':[0,1,2],'seen':[3],'start':[4],'risk':[1],'low':[0],'mid':[2]}
    for name,g in summary['groups'].items():
        subset=[t for t in trials if t['group']==name]
        assert len(subset)==6 and g['size']==data['groups'][name]['size']
        for part,idx in parts.items():
            values={k:[] for k in g['parts'][part]['models']}
            clean={k:[] for k in values}
            for t in subset:
                assert len(t['counts'])==g['docs'] and sum(map(sum,t['counts']))==g['size']
                def totals(rows):
                    selected=[sum(row[j] for j in idx) for row in rows]
                    assert len(selected)==len(t['overlap'])
                    return sum(selected),sum(v for v,h in zip(selected,t['overlap']) if not h)
                n,m=totals(t['counts'])
                for k in values:
                    x,y=totals(t['loss'][k])
                    values[k].append(x/n)
                    clean[k].append(y/m)
            for k,v in values.items():check(mean(v),g['parts'][part]['models'][k])
            for k,stats in g['parts'][part]['gains'].items():
                key='shared.'+k.split('.')[1]
                gains=[x-y for x,y in zip(values[k],values[key])]
                check(mean(gains),stats['mean'])
                check(mean(clean[k])-mean(clean[key]),stats['clean'])
                assert stats['wins']==sum(v>0 for v in gains)
                for x,y in zip(gains,stats['by_seed'],strict=True): check(x,y)
    assert [t['passed'] for t in summary['tests']]==[False,False,True,True]
    assert not summary['passed'] and summary['audit']['error']<4e-14
    assert summary['audit']['baseline_readings']==18150 and summary['audit']['baseline_error']==0
    for name,r in bench['models'].items():
        assert fit['trials'][SEEDS.index(900)]['runs'][name+'.644']['sha']==r['sha']
        assert len(r['runs'])==3 and len({t['sha'] for t in r['runs']})==1
        check(r['train_s'],sum(r['ns'])/1e9)
        check(r['us'],median(x['ns'] for x in r['runs'])/1e10)
        check(r['known_s'],r['train_s']+10*r['us'])
        check(r['ratio'],369000000/r['known_s'])
    scores=verify_qa(audit,bench)
    embedded=json.loads((HERE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
    assert embedded==dict(**summary,books=books,bench=bench['models'],qa_scores=scores)
    print('PASS: 108 main and 24 diagnostic runs, paired losses, 7 QA controls/models, costs, HTML')


if __name__=='__main__':
    main()
