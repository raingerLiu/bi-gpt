"""Offline checks against saved documents, generated case data, likelihoods and page."""
from pathlib import Path
from statistics import mean,median
from math import isclose
from hashlib import sha256
import json, gzip, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import HERE, A11, OLD, ROOT, RES, SEEDS, load, verify, digest
from prepare import AUDIT
from rank import rates
from recall import summarize, FORMS
from cases import generate, audit
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer


def equal(a,b):
    assert isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)


def unpack(name,sha):
    path=RES/f'{name}.json.gz'
    assert digest(path)==sha
    return json.loads(gzip.decompress(path.read_bytes()))


def compare_text(data,fit,rows,abl,arms,summary):
    assert tuple(t['seed'] for t in rows)==SEEDS
    for t,x,m in zip(rows,abl,fit['trials'],strict=True):
        assert t['seed']==x['seed']==m['seed']
        assert m['total']==m['state']+m['scratch']+m['weights']+512*1024+15360<=644*1024
        assert sum(m['rows'])==1<<20
        for (_,p,b),z in zip(t['docs'],x['docs'],strict=True):
            assert sum(r[0] for r in p)==sum(r[0] for r in b)
            n=sum(r[0] for r in p)
            equal(sum(r[2]-r[6] for r in p)/n,sum(r[4] for r in b)/n)
            for part,loss in zip(p,z,strict=True):part.append(loss)
    for group,g in summary['groups'].items():
        selected=[t['docs'] for t in rows if t['group']==group]
        assert len(selected)==6
        for docs in selected:
            assert len(docs)==data['groups'][group]['docs']
            assert sum(row[0] for _,p,_ in docs for row in p)==g['size']
        for name,idx in [('all',[0,1,2]),('seen',[1]),('unseen',[0]),('start',[2])]:
            totals=[]
            clean=[]
            for docs in selected:
                for flag,store in [(False,totals),(True,clean)]:
                    n,*values=map(sum,zip(*(p[i] for overlap,p,_ in docs if not (flag and overlap) for i in idx)))
                    store.append(dict(zip(arms+['noscores'],[x/n for x in values],strict=True)))
            for k,v in g['parts'][name]['models'].items():
                equal(v,mean(x[k] for x in totals))
            for k,v in g['parts'][name]['comparisons'].items():
                by=[x[k]-x['bridge'] for x in totals]
                equal(mean(by),v['mean'])
                equal(mean(x[k]-x['bridge'] for x in clean),v['clean'])
                assert sum(x>0 for x in by)==v['wins']
                for a,b in zip(v['by_seed'],by,strict=True):equal(a,b)
    assert not summary['recall_passed'] and not summary['text_passed'] and summary['sampling_passed']
    assert [x['passed'] for x in summary['tests']]==[False,True,True]


def compare_recall(rec,cases,ranks,rank,diagnostic,summary):
    items=generate()
    raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in items).encode('ascii')
    assert json.loads(json.dumps(audit(raw)))==rec['audit'] and sha256(raw).hexdigest()==rec['audit']['sha256']
    for item,record in zip(items,cases,strict=True):
        assert all(record[k]==v for k,v in item.items() if k!='body')
        for form in FORMS:
            for i,x in enumerate(record['results'][form]):
                if form=='absent':
                    assert not x['aligned']
                    continue
                body=item['body'][i]
                key=item['other'] if form=='other' else item['key']
                question=item['query'] if form=='query' else item['paraphrase'].replace(item['key'],key)
                text=body+question
                value=item['distractor'] if form=='other' else item['answers'][i]
                pos=len(text)-x['gap']-x['distance']+x['offset']
                assert (pos==text.index(value))==x['aligned']
                if x['offset']:
                    assert x['output']['span']==text[pos:pos+4].encode().hex()
                    assert 33<=len(text)-pos<=8192
                    if x['key']:assert text.index(key)+x['distance']==text.rindex(key)
    for name in FORMS: assert summarize(cases,name)==rec['counts'][name]
    assert len(ranks)==12
    for trial,st,diag in zip(ranks,rank['trials'],diagnostic['trials'],strict=True):
        assert trial['seed']==st['seed']==diag['seed']
        assert len(trial['docs'])==768 and rates(trial['docs'])==st['scores']
    assert rank['trials'][6]['seed']==900 and rank['trials'][6]['scores'][1]['both']==620
    assert rec['counts']['paraphrase']['all']['aligned']==768
    assert rec['counts']['paraphrase']['all']['bridge']['correct']==0
    for name,x in summary['sensitivity'].items():
        assert x['per_seed']==[v['tests'][name]['aligned']['correct'] for v in diagnostic['trials']]
        equal(mean(x['per_seed'])/768,x['mean'])


def main():
    records=[load(k) for k in ('data','fit','score','ablation','bench','recall','diagnostic','summary','rank','zero')]
    data,fit,sc,ab,bench,rec,diagnostic,summary,rank,zero=records
    for r in records[1:]:verify(r['sources'])
    assert data['script']==digest(HERE/'prepare.py') and data['audit']==digest(AUDIT)
    assert data['plan']==digest(HERE/'PLAN.md') and data['old']==digest(OLD/'results/data.json')
    assert data['range'][0]==json.loads((A11/'results/data.json').read_text())['range'][1]+1
    assert sum(r['cpu_ns'] for r in records)<1800*10**9
    compare_text(data,fit,unpack('docs',sc['sha']),unpack('ablation',ab['sha']),sc['arms'],summary)
    cases=unpack('cases',rec['sha'])
    ranks=unpack('rank',rank['sha'])
    compare_recall(rec,cases,ranks,rank,diagnostic,summary)
    i=SEEDS.index(900)
    trees=json.loads((OLD/'results/fit.json').read_text())['trials'][i]
    prior=json.loads((A11/'results/fit.json').read_text())['trials'][i]
    expected=dict(wide=trees['wide']['sha'],gate=prior['sha'],extra=fit['trials'][i]['sha'])
    for name,m in bench['models'].items():
        assert all(x['sha']==expected[k] for k,x in m['train'].items())
        equal(m['train_s'],sum(sum(x['ns']) for x in m['train'].values())/1e9)
        assert len(m['runs'])==3 and len({r['sha'] for r in m['runs']})==1
        equal(m['us'],median(r['ns'] for r in m['runs'])/1e10)
        equal(m['known_s'],m['train_s']+10*m['us'])
        equal(m['ratio'],369000000/m['known_s'])
        assert m['diversity']['longest']<1000 and min(m['diversity']['unique8'])>16380
    assert digest(RES/'qa.jsonl')==bench['qa']
    qa=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    for bank in ('base','gen'):
        qs=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
        for model in ('base','bridge'):
            assert compare(qs,{v['id']:v['answers'][model]['answer'] for v in qa if v['bank']==bank})==bench['audit'][bank][model]
            control=zero['banks'][bank]
            assert compare(qs,{k:v.split('\n')[0] for k,v in control['raw'][model].items()})==control['audit'][model]
        assert compare(qs,{q['id']:static_answer(q['q']) for q in qs})==bench['audit'][bank]['static']
    page=json.loads((HERE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
    assert page.pop('rank')==ranks[i]['docs'] and page.pop('bench')==bench['models']
    for x,y in zip(page.pop('cases'),cases,strict=True):
        for k in ('paraphrase','other'):
            for h,j in zip(x['results'][k],y['results'][k],strict=True):
                assert h=={m:j['output'][m] for m in ['span','bridge']}
        x.pop('results')
        assert all(y[k]==v for k,v in x.items())
    assert page==summary
    print('PASS: 12 pools, 8 arms, 384 paired cases, 9,216 choice trials, 2 QA banks, costs and HTML')


if __name__=='__main__':
    main()
