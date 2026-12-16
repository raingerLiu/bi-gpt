"""Check the A25 archive against the separate source and scoring replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common25 import *

def main():
    for f in R.glob('*.json'):verify(json.loads(f.read_text())['sources'])
    data=load('data')
    assert digest(R/'segments.gz')==data['sha']
    ids=json.loads(gzip.decompress((R/'segments.gz').read_bytes()))
    all_sources=set()
    for group,rows in ids.items():
        sources={r[0] for r in rows}
        assert all_sources.isdisjoint(sources)
        all_sources.update(sources)
        assert data['stats'][group]==dict(n=sum(r[3] for r in rows),sources=len(sources),segments=len(rows))
    independent=json.loads((P/'tests/independent.json').read_text())
    for k,v in independent['splits'].items():assert data['files'][k]==v['sha256']
    assert independent['tree_sha256']==load('small_tree')['files']['tree.512']
    for mode,gate in independent['gates'].items():
        assert not gate['differences'] and gate['sha256']==load('gates')['files'][mode+'.gate']
    check=load('pilot')
    assert digest(R/'pilot.gz')==check['sha'] and not check['passed']
    rows=json.loads(gzip.decompress((R/'pilot.gz').read_bytes()))
    for a,b,meta in zip(rows['pilot'],independent['segments'],ids['pilot'],strict=True):
        assert meta[:2]==b[:2] and meta[-1]==b[2]==a[0]+a[5]+a[10]
        assert b[6]==a[10]
        for j in (1,2,3):
            assert abs(a[j]+a[j+5]+a[j+10]-b[j+2])<1e-5 and abs(a[10+j]-b[6+j])<1e-5
    for k,part in rows.items():
        score=check['stats'][k]
        n=score['groups']['all']['bytes']
        assert sum(row[-2] for row in part)==score['fallback_bits']
        for i,m in enumerate(check['arms'],1):
            loss=sum(sum(row[i:15:5]) for row in part)
            assert abs(loss/n-score['groups']['all'][m])<1e-9
        d=load('diagnose')['groups'][k]
        assert abs(sum(row[1]-row[4] for row in d)/n-score['delta'])<1e-8
    print('PASS A25 split, two gates, per-segment independent losses and cross-application')
if __name__=='__main__':main()
