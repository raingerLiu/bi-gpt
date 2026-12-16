"""Verify saved models' metrics and offline interactive report without runtime data."""
from pathlib import Path
from math import isclose
from statistics import mean, median
import sys, json, gzip, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import RES, ROOT, OLD, A11, A12, HERE, SEEDS, load, verify, digest
from prepare import AUDIT, HOLD
from recall import FORMS, ARMS, label, summarize
from snapshot import snapshot
from cases import generate, audit
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer


def equal(a,b):
    assert isclose(a,b,rel_tol=1e-9,abs_tol=1e-10),(a,b)


def unpack(path,sha):
    assert digest(path)==sha
    return json.loads(gzip.decompress(path.read_bytes()))


def text_checks(sc,diag,summary):
    rows=unpack(RES/'docs.json.gz',sc['sha'])
    assert tuple(t['seed'] for t in rows)==SEEDS
    for name,g in summary['groups'].items():
        chosen=[r for r in rows if r['group']==name]
        assert len(chosen)==6 and g['size']==load('data')['groups'][name]['size']
        for t in chosen:
            assert t['budget']==summary['space']['budget']<=644*1024
            assert len(t['docs'])==g['docs']
            for _,parts,usage,counts in t['docs']:
                n=sum(x[0] for x in parts)
                equal(sum(x[1]-x[3] for x in parts)/n,counts[3]/n)
                for starts,active,hits,planned in usage:
                    assert starts<=active<=planned<=starts*12 and hits<=active
        for part,idx in [('all',[0,1,2]),('seen',[1]),('unseen',[0]),('start',[2])]:
            results,clean=[],[]
            for i,t in enumerate(chosen):
                for remove,out in [(False,results),(True,clean)]:
                    totals=[]
                    for j,(hit,p,_,_) in enumerate(t['docs']):
                        if hit and remove:continue
                        for k in idx:
                            totals.append(p[k]+([diag[i]['loss'][j][k]] if name=='hold' else []))
                    n,*values=map(sum,zip(*totals))
                    out.append(dict(zip(list(ARMS)+(['relax'] if name=='hold' else []),
                                        (v/n for v in values),strict=True)))
            r=g['parts'][part]
            for key,x in r['models'].items():equal(x,mean(t[key] for t in results))
            for key,v in r['comparisons'].items():
                by=[t[key]-t['span'] for t in results]
                assert sum(x>0 for x in by)==v['wins']
                equal(mean(by),v['mean'])
                equal(mean(t[key]-t['span'] for t in clean),v['clean'])
                for a,b in zip(v['by_seed'],by,strict=True):equal(a,b)
    assert summary['groups']['hold']['parts']['all']['comparisons']['base']['wins']==0


def question_checks(rec,diag,summary):
    items=generate()
    raw=''.join(json.dumps(t,separators=(',',':'))+'\n' for t in items).encode('ascii')
    assert hashlib.sha256(raw).hexdigest()==rec['manifest']['sha256']
    assert json.loads(json.dumps(audit(raw)))==rec['manifest']
    for trial,s,ablate,metrics in zip(rec['trials'],HOLD,diag,summary['cases'],strict=True):
        assert s==trial['seed']==ablate['seed']==metrics['seed']
        records=unpack(RES/f'{s}.json.gz',trial['sha'])
        assert summarize(records)==trial['counts']
        for a,r,z in zip(items,records,ablate['raw'],strict=True):
            assert all(r[k]==v for k,v in a.items() if k!='body')
            for form in FORMS:
                for j,x in enumerate(r['results'][form]):
                    prompt=a['body'][j]+a[form]
                    y=label(a,form,j)
                    assert x['target']==(len(prompt)-prompt.index(y) if y else 0)
                    assert all(33<=opt[0]<=8192 and 0<=opt[1]<=12 for opt in x['options'])
                    for arm in ARMS:
                        q=x[arm]
                        raw=bytes.fromhex(q['raw'])
                        assert len(raw)==12
                        start=len(prompt)-q['distance']
                        assert raw.startswith(prompt[start:start+q['left']].encode())
                    x['span']['raw']=z[form][j]
                    x['span']['over']=0
        relaxed=summarize(records)
        for k,counts in relaxed.items():
            assert metrics[k]['relaxed_joint']==counts['paraphrase']['span']['joint']
            for f,values in metrics[k]['relaxed'].items():
                assert all(counts[f]['span'][m]==x for m,x in values.items())
    return items


def main():
    all_results=[load(k) for k in ('pilot','data','score','bench','recall','diagnostic','trace','zero','summary')]
    pilot,data,sc,bench,rec,diagnostic,trace,zero,summary=all_results
    for r in all_results[2:]:verify(r['sources'])
    assert sum(r['cpu_ns'] for r in all_results)<1800*10**9
    assert digest(HERE/'prepare.py')==data['script'] and digest(AUDIT)==data['audit']
    assert data['range'][0]==json.loads((A12/'results/data.json').read_text())['range'][1]+1
    assert summary['audit']['undo']['mismatches']==0 and summary['audit']['checks']==3258
    assert not summary['text_passed'] and not summary['recall_passed'] and summary['sampling_passed']
    diag=unpack(RES/'diagnostic.json.gz',diagnostic['sha'])
    text_checks(sc,diag,summary)
    items=question_checks(rec,diag,summary)
    for k,g in trace['groups'].items():
        assert g['output']==rec['trials'][0]['counts'][k]['paraphrase']['span']['joint']
    i=SEEDS.index(900)
    old=json.loads((OLD/'results/fit.json').read_text())['trials'][i]
    prior=json.loads((A11/'results/fit.json').read_text())['trials'][i]
    weights=json.loads((A12/'results/fit.json').read_text())['trials'][i]
    expected=dict(wide=old['wide']['sha'],gate=prior['sha'],extra=weights['sha'])
    for m in bench['models'].values():
        assert all(v['sha']==expected[k] for k,v in m['train'].items())
        equal(m['train_s'],sum(sum(t['ns']) for t in m['train'].values())/1e9)
        assert len(m['runs'])==3 and len({t['sha'] for t in m['runs']})==1
        equal(m['us'],median(t['ns'] for t in m['runs'])/1e10)
        equal(m['known_s'],m['train_s']+10*m['us'])
        equal(m['ratio'],369000000/m['known_s'])
    assert digest(RES/'qa.jsonl')==bench['qa']
    qa=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    for bank in ('base','gen'):
        questions=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
        for k in ('base','span'):
            assert compare(questions,{r['id']:r['answers'][k]['answer'] for r in qa if r['bank']==bank})==bench['audit'][bank][k]
            cold=zero['banks'][bank]
            assert compare(questions,{i:x.split('\n')[0] for i,x in cold['raw'][k].items()})==cold['audit'][k]
        assert compare(questions,{q['id']:static_answer(q['q']) for q in questions})==bench['audit'][bank]['static']
    page=json.loads((HERE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
    assert page==snapshot(items)
    print('PASS: 12 pools, intervention losses, 6 × 576 pairs, hashes, QA, timings and HTML')


if __name__=='__main__':
    main()
