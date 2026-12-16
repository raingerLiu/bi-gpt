"""Verify archived measurements and inline report without private data or binary weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import totals,MODES,vec
from common import *


def view():
    scores=fetch('scores')
    path=R/'cases.gz'
    assert digest(path)==scores['sha']
    rows=json.loads(gzip.decompress(path.read_bytes()))
    assert all(i==c['id'] for i,c in enumerate(rows)) and len(rows)==scores['n']==3458
    clean=[c for c in rows if c['clear']]
    assert len(clean)==scores['clear']==1713
    assert totals(rows)==scores['all_scores'] and totals(clean)==scores['clear_scores']
    for m,(diff,_,_) in scores['paired'].items():
        assert diff==sum(vec(c,'full',4,1)[2]-vec(c,m,4,1)[2] for c in rows)
    proof=read(P/'tests/rescore.json')
    split=read(P/'tests/split_check.json')
    files={}
    for p in R.glob('*.json'):
        stage=read(p)
        verify(stage['sources'])
        files.update(stage.get('files',{}))
    for d in [proof,split]:
        for name,h in d['sha256'].items():
            assert h==({'final-map.gz':digest(MAP),'final.bin':TRAIN_SHA}|files)[name]
    assert split['source_overlap']==split['duplicate_full_or_five_word_signatures']==0
    assert not any(g['source_errors'] or g['byte_or_position_errors'] for g in split['groups'].values())
    assert proof['audit']['verified_output_words']==sum(len(c['votes'][m]['positions']) for m in MODES for c in rows)
    for k,v in scores['all_scores'].items():
        for n,(match,wrong,net) in enumerate(v):
            name='all_candidates' if k=='any' else k+('_5' if n%2 else '_1')
            ref=proof['thresholds']['3' if n>=2 else '4'][name]
            assert (match,wrong,net)==(ref['hits'],ref['wrong9'],9*ref['hits']-ref['wrong9'])
    assert fetch('signal')['selected']==7
    for m,v in fetch('model')['train'].items():
        assert v[:2]==fetch('retrain')['train'][m][:2]
    assert set(fetch('retrain')['checks'].values())=={204}
    reviews=fetch('review')['rows']
    other=(P/'tests/second.tsv').read_text().splitlines()
    merged=[]
    for j,((idx,modes,tag,reason),second) in enumerate(zip(reviews,other,strict=True)):
        n,b,why=second.split('\t')
        assert int(n)==j and b in {'Y','N','P'} and why
        merged.append([idx,modes,tag,b,reason,why])
    for m in ['static','full']:
        matches=[i for i,arms,*_ in merged if m in arms]
        assert sorted(matches)==[i for i,c in enumerate(rows) if c['votes'][m]['ranks'][0]==1]
        assert sum(a==b=='Y' for _,arms,a,b,*_ in merged if m in arms)==3
    assert len(merged)==65
    return dict(n=len(rows),clean=len(clean),scores=scores['all_scores'],cleanscores=scores['clear_scores'],
                diff=scores['paired'],review=merged,logs=fetch('pipeline')['runs'])


if __name__=='__main__':
    snap=view()
    p=P/'report.html'
    before,s=p.read_text().split('id="data">')
    raw,after=s.split('</script>',1)
    if '--embed' in sys.argv:
        raw=json.dumps(snap,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
        p.write_text(before+'id="data">'+raw+'</script>'+after)
    assert json.loads(raw)==snap and 'https://' not in after
    print('PASS: source identities, frozen files, held ranks, controls, 65 reviews, score and report consistency')
