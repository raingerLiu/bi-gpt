"""Rebuild the randomized union of successful first reads. Keep website text local."""
from common import *

def examples():
    rows=json.loads(gzip.decompress((R/'cases.gz').read_bytes()))
    q,r=[(D/('held.'+f)).read_bytes().split(b'\n')[:-1] for f in ('q','r')]
    modes=['full','static']
    outputs={m:(D/(m+'.out')).read_bytes().splitlines() for m in modes}
    out=[]
    for i,c in enumerate(rows):
        by_word=defaultdict(list)
        for m in modes:
            if c['votes'][m]['ranks'][0]!=1:continue
            fields=outputs[m][i].split()
            by_word[fields[3+2*int(fields[2])].decode()].append(m)
        for w,names in by_word.items():out.append([i,names,q[i].decode(),r[i].decode(),w])
    out.sort(key=lambda x:sha256(str(x[0]).encode()+x[-1].encode()).digest())
    return out

def main():
    t=cpu()
    pin('model','full.out','static.out')
    pin('split','held.q','held.r')
    assert fetch('scores')['sha']==digest(R/'cases.gz')
    out=examples()
    (D/'review.json').write_text(json.dumps([[v[2],v[3],v[4]] for v in out]))
    labels=(P/'review.tsv').read_text().splitlines()
    stats=defaultdict(Counter)
    rows=[]
    for j,(v,line) in enumerate(zip(out,labels,strict=True)):
        k,label,reason=line.split('\t')
        assert int(k)==j and label in ('Y','P','N')
        for m in v[1]:stats[m][label]+=1
        rows.append([v[0],v[1],label,reason])
    write('review',dict(sources=hashes(P/'review.py',P/'review.tsv',R/'scores.json'),stats=stats,rows=rows,cpu_ns=cpu()-t))
    print(stats)
if __name__=='__main__':main()
