"""Independent structural and probability checks against the frozen A06 matrix."""
from pathlib import Path
import hashlib,json,sys
from audit import load, audit

HERE=Path(__file__).resolve().parents[1]
OUT=HERE.parents[1]/'.runtime/a06'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    matched = total = 0
    peak = 0
    matrix = HERE/'results/matrix.json'
    runs = json.loads(matrix.read_text())
    for name,h in runs['sources'].items():
        assert digest(HERE/name)==h, name
    for t in runs['trials']:
        for name,trial in t['runs'].items():
            path=OUT/str(t['seed'])/(name+'.bin')
            cap=1024*int(name.split('-')[1])
            assert digest(path)==trial['sha'] and path.stat().st_size==trial['bytes']<=cap
            rows=audit(path,OUT/(t['group']+'.eval'),count=10,budget=cap)
            for row in rows:
                n,bits,_=trial['docs'][row['index']]
                assert row['bytes']==n
                error=abs(row['bits']-bits)/n
                assert error < 1e-9
                peak=max(peak,error)
                matched+=1
            total+=1
    assert total==192 and matched==1920
    result=dict(matrix=digest(matrix), checkpoints=total,documents=matched,max_gap_bpb=peak)
    (HERE/'results/verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    main()
