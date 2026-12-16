"""Post-hoc: separate short matches from long runs and drop repeat-heavy documents."""
import json, gzip
from train import HERE, RES, OUT, TRAIN, SEEDS, cpu, run, hashes, verify, build, digest, load, save, parallel


def main():
    start=cpu()
    src=hashes([HERE/'spans.py',HERE/'tests/spans.cpp',RES/'score.json'])
    score=load('score')
    verify(score['sources'])
    verify(load('fit')['sources'])
    assert digest(RES/'docs.json.gz')==score['sha']
    prior=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    build('spans',HERE/'tests/spans.cpp')

    def task(s,core):
        t=prior[SEEDS.index(s)]
        lines=run(core,'./spans',TRAIN/f'{s}.w.512',TRAIN/f'{s}.full.644',OUT/f'{s}.gate',
                  OUT/(t['group']+'.eval')).splitlines()
        docs=[]
        for line,(_,p,_) in zip(lines,t['docs'],strict=True):
            a=line.split()
            b=[[int(a[j]),int(a[j+1]),float(a[j+2]),float(a[j+3])] for j in range(0,20,4)]
            assert sum(x[0] for x in b)==sum(x[0] for x in p)
            for k,u in [(2,3),(3,8)]:
                assert abs(sum(x[k] for x in b)-sum(x[u] for x in p))<1e-5
            docs.append(b)
        return dict(seed=s,group=t['group'],docs=docs)

    rows=parallel(task,SEEDS)
    path=RES/'spans.json.gz'
    path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    res={}
    for group in ('dev','hold'):
        data=[r['docs'] for r in rows if r['group']==group]
        for t in data[1:]:
            assert all([b[:2] for b in x]==[b[:2] for b in y] for x,y in zip(data[0],t,strict=True))
        counts=[sum(b[0] for b in x) for x in data[0]]
        savings=[sum(b[2]-b[3] for t in data for b in t[i])/len(data) for i in range(len(counts))]
        order=sorted(range(len(counts)),key=lambda i:data[0][i][-1][0]/counts[i],reverse=True)
        keep=order[(len(order)+9)//10:]
        by_length=[]
        for j in range(5):
            n=sum(x[j][0] for x in data[0])
            correct=sum(x[j][1] for x in data[0])
            gain=sum(x[j][2]-x[j][3] for t in data for x in t)/len(data)
            by_length.append(dict(n=n,hits=correct,contribution=gain/sum(counts),gain=gain/n))
        res[group]=dict(bins=by_length,docs=len(order),wins=sum(v>0 for v in savings),
                        trimmed=len(keep),trim_gain=sum(savings[i] for i in keep)/sum(counts[i] for i in keep))
        print(group,res[group])
    save('spans',dict(sources=src,sha=digest(path),groups=res,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
