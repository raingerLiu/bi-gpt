from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from trace import *

def main():
    v=check27('trace')
    sample=check27('sample')
    raw=unzip('rows',v['sha'])
    cases=unzip('pairs',sample['sha'])
    assert len(cases)==sample['pairs']==5798 and len({s for ab in cases for s,*_ in ab})==len(cases)*2
    proof=json.loads((P27/'tests/independent.json').read_text())
    assert v['logs']['fixed']==dict(n=proof['q16_values'],sha=proof['q16_sha256'])
    cols=proof['columns']
    for (ids,_),row,(g,x,y,a,b) in zip(old(),raw['fixed'],proof['rows'],strict=True):
        assert ids==[g,x,y]
        for name,label in [('final','q'),('history','history'),('tree','tree'),('before_residual','base'),
                           ('near_address','near'),('far_address','far'),('raw','raw'),('packed','term'),
                           ('sum','sum'),('clipped','delta')]:
            j=cols.index(name)
            assert bool(a[j]+b[j])==bool(row[0]&(1<<FLAG.index(label)))
    for tag in ('base','gen','reverse','comp','primary'):
        rows=[r for r,(g,*_) in zip(raw['fixed'],proof['rows']) if (g in ('reverse','comp') if tag=='primary' else g==tag)]
        assert summarize(rows)==v['metrics'][tag]
    for tag in ['isolated','context']:
        assert len(raw[tag])==len(cases)
        assert summarize(raw[tag])==v['metrics'][tag]
        for lo,hi in [(11,15),(16,20),(21,40)]:
            valid=[r for r,(a,b) in zip(raw[tag],cases) if lo<=a[5]-a[4]<=hi]
            assert summarize(valid)==v['metrics'][tag+str(lo)]
    print('PASS A27: 382880 probabilities, pair-level activation differences and 5798 natural pairs')

if __name__=='__main__':main()
