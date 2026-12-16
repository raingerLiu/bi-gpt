import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import gzip


def main():
    start=cpu()
    src=hashes([HERE/'tests/collisions.cpp',HERE/'tests/collisions.py',RES/'score.json',RES/'fit.json'])
    build('collisions',HERE/'tests/collisions.cpp')
    targets=load('fit')['trials']
    p=RES/'score.json.gz'
    assert digest(p)==load('score')['sha']
    counts={(t['seed'],t['group']):sum(b[1] for doc in t['docs'] for b in doc if b[0]&1)
            for t in json.loads(gzip.decompress(p.read_bytes()))}
    trials=[]
    for s in SEEDS:
        validate(s)
        tab=OUT/f'{s}.long'
        target=targets[str(s)]['long']
        assert digest(tab)==target['sha']['long']
        raw=run(5,'./collisions',tab,inputs(s)[0],inputs(s)[-1],OLD/'dev.eval',OUT/'hold.eval')
        matches,aliases=map(list,zip(*(map(int,r.split()) for r in raw.splitlines())))
        assert matches[1:]==[target['matched'][0],counts[s,'dev'],counts[s,'hold']]
        print(s,matches,aliases,flush=True)
        trials.append(dict(seed=s,matches=matches,aliases=aliases))
    verify(src)
    save('collisions',dict(sources=src,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
