"""Verify the exact history join on a sample by raw substring set matching."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import HERE, RES, OUT, TRAIN, cpu, load, save, digest, hashes
from prepare import docs, LEVELS


def main():
    start=cpu()
    data=load('data')
    s=900
    src=hashes([HERE/'tests/labels.py',RES/'labels.json'])
    tests=[]
    for group in ('dev','hold'):
        q=next(t for t in load('labels')['trials'] if t['seed']==s and t['group']==group)
        p=OUT/f'{s}.{group}.labels'
        assert digest(p)==q['sha']
        labels=p.read_bytes()
        offset=0
        for i,row in enumerate(docs(OUT/f'{group}.eval')):
            label=labels[offset:offset+len(row)]
            offset+=len(row)
            if i<10 or i in q['overlap']:
                tests.append((row,label,i in q['overlap']))
    wanted={row[j-7:j] for row,_,_ in tests for j in range(7,len(row))}
    seen={}
    # The calibration segment is appended to each training level.
    def mark(path,k):
        for r in docs(path):
            for end in range(7,len(r)):
                key=r[end-7:end]
                if key in wanted:seen.setdefault(key,k)
    assert digest(TRAIN/'900.cal')==data['pools']['900']['cal']
    mark(TRAIN/'900.cal',1)
    skip=0
    for k,mb in enumerate(LEVELS,1):
        p=OUT/f'900.{mb}.base'
        assert digest(p)==data['pools']['900']['levels'][str(mb)]['base']
        count=0
        for i,row in enumerate(docs(p)):
            if i>=skip:
                for j in range(7,len(row)):
                    key=row[j-7:j]
                    if key in wanted:seen.setdefault(key,k)
            count+=1
        skip=count
    total=0
    for row,labels,_ in tests:
        assert labels[:7]==bytes([4])*7
        assert all(seen.get(row[i-7:i],0)==labels[i] for i in range(7,len(row)))
        total+=len(row)
    print(s,len(tests),total,len(wanted))
    save('label-check',dict(seed=s,docs=len(tests),bytes=total,keys=len(wanted),sources=src,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
