"""Verify the archived scientific claims independently of the recorded CPU timings."""
from pathlib import Path
from statistics import mean
import json
import hashlib

HERE = Path(__file__).resolve().parents[1]


def load(name):
    doc = json.loads((HERE / 'results' / (name+'.json')).read_text())
    if not isinstance(doc, dict):
        return doc
    for file,digest in doc.get('hashes',{}).items():
        assert digest == hashlib.sha256((HERE/file).read_bytes()).hexdigest(), file
    return doc.get('trials',doc)


def score(rows, mode):
    return round(100 * mean(1 - r['runs'][mode]['test_errors'] / r['test'] for r in rows),2)


def wins(rows, a, b):
    return sum(r['runs'][a]['test_errors'] < r['runs'][b]['test_errors'] for r in rows)


def verify():
    joint = load('joint_audit')
    assert sum(row['all']['same_gate'] for row in joint['exhaustive'].values()) == 122880
    assert all(row['all']['same_gate_mismatch'] == 0 for row in joint['exhaustive'].values())
    assert joint['replay']['counts']['all']['gain_mismatch'] == 277
    initial = load('holdout')
    assert len(initial) == 576
    for trial in initial:
        assert trial['train']+trial['test']==1 << trial['width']
        for mode in ('bit','random','gate','merge'):
            assert trial['runs'][mode]['regressions']==trial['runs'][mode]['gaps']==0
    primary=[r for r in initial if (r['width'],r['train'],r['task'])==(12,512,'teacher')]
    assert len(primary)==24 and wins(primary,'merge','gate')==14
    assert [score(primary,k) for k in ('gate','merge')]==[82.52,93.97]
    fresh=load('replication')
    teachers=[r for r in fresh if r['task']=='teacher']
    carry=[r for r in fresh if r['task']=='carry']
    assert len(fresh)==192 and wins(teachers,'merge8','gate8')==38
    assert [score(teachers,k) for k in ('merge8','gate8','cart')]==[96.52,82.06,87.11]
    assert [score(carry,k) for k in ('merge8','cart')]==[81.24,94.56] and wins(carry,'cart','merge8')==48
    add=json.loads((HERE/'results/carry.json').read_text())
    assert add['script_sha256']==hashlib.sha256((HERE/'carry.py').read_bytes()).hexdigest()
    known=[r for r in add['trials'] if r['train']==128]
    assert not add['majority_representable'] and add['any_binary_grouping_unique']==152
    assert len(known)==48 and all(r['runs']['tri']['rule']==232 and r['runs']['tri']['wide_errors']==0 for r in known)
    assert [score(known,k) for k in ('binary','tri')]==[74.93,100]
    old=load('wiring-original')
    new=load('wiring-pruned')
    confirm=load('wiring-confirm')
    assert len(old)==len(new)==432 and len(confirm)==144
    for a,b in zip(old,new,strict=True):
        assert all(a[k]==b[k] for k in ('task','seed','hidden','train','width','cart_errors','fixed_errors'))
        assert a['status']!='fit' or a['solution']==b['solution']
    for data,n,size,hits,accuracy in [(new,12,128,16,98.62),(new,12,512,48,100),
                                     (confirm,12,512,41,99.87),(new,16,512,20,99.72)]:
        rows=[r for r in data if (r['task'],r['width'],r['train'])==('carry',n,size)]
        assert len(rows)==48 and sum(r['order_ok'] for r in rows)==hits
        assert sum(r['test_errors']==0 for r in rows)==hits
        assert round(100*mean(1-r['test_errors']/r['test'] for r in rows),2)==accuracy
    raw=load('query')
    traces=load('query_trace')
    assert len(raw)==len(traces)==96 and all(r['high_ok'] for r in raw)
    for method,counts in [('active',[41,51,72,81,93,95,96,96,96]),('random',[41,42,42,42,42,43,43,43,43])]:
        for i, count in enumerate(counts):
            assert sum(r[method][min(i,len(r[method])-1)]['correct'] for r in traces)==count
        assert all(t['seed']==r['seed'] and t[method][-1]['error']==r['arms'][method]['scores']['8']['errors']
                   for r,t in zip(raw,traces,strict=True))
    assert sum(len(t['active'])-1 for t in traces)==207
    assert sum(t['active'][-1]['error'] for t in traces)==0
    html=(HERE/'report.html').read_text()
    assert json.loads(html.split('id="records">',1)[1].split('</script>',1)[0])==traces
    print('PASS: source hashes, training bounds, paired results, 96 interactive traces')


if __name__=='__main__':
    verify()
