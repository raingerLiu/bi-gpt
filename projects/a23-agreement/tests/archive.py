"""Verify the evidence displayed offline, without reading private text or rerunning timing."""
import sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summary import *


def main():
    for p in [*R.glob('*.json'),*RES.glob('*.json')]:
        verify(read(p)['sources'])
    assert digest(R/'windows.gz')==get('frozen')['sha']
    windows=json.loads(gzip.decompress((R/'windows.gz').read_bytes()))
    a,b=load('graded'),get('graded')
    f=load('frozen')
    assert sorted(f['wrong'])==list(range(108)) and all(i!=j for i,j in enumerate(f['wrong']))
    assert len(f['pairs'])==28 and get('audit')['rows']==13824
    assert all(v['matching_rows']==540 for v in load('replay')['proof']['arms'].values())
    known={}
    for stage in (a,b):
        need=set()
        for i,t in enumerate(stage['records']):
            for k,vs in t['arms'].items():
                j=f['wrong'][i] if k.endswith('wrong') else int(re.search(r'\d+',k)[0]) if k[-1].isdigit() else i
                if stage is a:
                    orig=f['results']['0' if k=='single' else '144'][j]['rows']
                else:
                    w=windows[j]
                    orig=[w['rows'][u] for u in w[k[:5]][:5]]
                for rank,(v,(d,x,y,*_)) in enumerate(zip(vs,orig,strict=True)):
                    key=v['key']
                    assert key==f"{t['id']}.{d}.{x}" and v['length']==y-x
                    assert v==known.setdefault(key,v)
                    if rank==0 or v['hits'][2]:need.add(key)
        if stage is b:need-=set(a['order'])
        assert len(need)==len(stage['order']) and need==set(stage['order'])
    s=snapshot()
    assert len(s['items'])==108
    assert [r['id'] for r in s['items'] if r['leak']]==['b054','g002','g052']
    for letter,expected in [('b',[2,0,18,0,18,0,22]),('g',[1,0,10,0,11,0,12])]:
        rows=[r for r in s['items'] if not r['leak'] and r['id'][0]==letter]
        assert [v[2][-1] for v in totals(rows).values()]==expected
    for k,c in zip(('main','local','agree'),(0,1,6)):
        assert pairs(s,k)==[c,0]
    assert [sum(r['diag'][k][1] for r in s['items'] if not r['leak']) for k in ('max_hits','word_hit')]==[96,16]
    path=P/'report.html'
    page=path.read_text()
    start,rest=page.split('id="data">')
    old,end=rest.split('</script>',1)
    if '--embed' in sys.argv:
        old=json.dumps(s,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
        path.write_text(start+'id="data">'+old+'</script>'+end)
    assert json.loads(old)==s
    assert len(a['order'])+len(b['order'])==873
    print('PASS 108 questions, 873 dual judgments, 28 swaps, controls, source hashes and offline data')


if __name__=='__main__':main()
