"""Measure retained retrieval without constructing votes. Exact ordering required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from freeze import *


def main():
    t=cpu()
    frozen=get('frozen')
    verify(frozen['sources'])
    assert digest(DATA)==TRAIN_SHA and digest(WORK/'index')==load('fit')['sha']
    assert digest(WORK/'questions.txt')==load('frozen')['sha'] and digest(R/'windows.gz')==frozen['sha']
    orig=(P/'src/agree.cpp').read_text()
    src=orig[:orig.index('        U a=p,b=z;')]+orig[orig.index('        U cuts=0;'):orig.index('        spans(idx.text')]
    src+='    }\n'+orig[orig.index('    return out;\n}'):].replace('mode<2','mode<1')
    src=src.replace('U left=origin+x.begin,right=origin+x.end;', '').replace('if(right-left<256){left=origin;x.begin=0;}','if(x.end-x.begin<256)x.begin=0;').replace(',origin=idx.start[x.doc]','')
    subprocess.run(['g++','-x','c++','-','-O3','-std=c++17','-march=native','-Wall','-Wextra','-Werror',
                    '-I',A22/'src','-o',D/'local'],input=src,text=True,check=True)
    ref=json.loads(gzip.decompress((R/'windows.gz').read_bytes()))
    times=[]
    for _ in range(3):
        log=list(map(int,run(23,D/'local',DATA,WORK/'index',WORK/'questions.txt',D/'no_vote').split()))
        lines=iter((D/'no_vote').read_text().splitlines())
        ns=[]
        for sample in ref:
            elapsed,n,hits=map(int,next(lines).split())
            ns.append(elapsed)
            assert n==len(sample['rows']) and sample['hits']==hits
            for r in sample['rows']:assert list(map(int,next(lines).split()[:8]))==r[:8]
            assert list(map(int,next(lines).split()))==sample['local']
            assert next(lines)==''
        assert not list(lines)
        times.append(dict(log=log,ns=ns))
    put('local',dict(sources=hashes(Path(__file__).resolve(),R/'frozen.json'),sha=sha256(src.encode()).hexdigest(),
                     times=times,cpu_ns=cpu()-t))


if __name__=='__main__':main()
