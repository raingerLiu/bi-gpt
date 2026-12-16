"""Post-hoc forced choice. In each document query both keys with the same suffix."""
import gzip, json, struct
from pathlib import Path
from tempfile import TemporaryDirectory
from train import HERE, RES, OUT, SEEDS, cpu, load, save, hashes, verify, digest, build, frozen, run, parallel


def rates(results):
    stats=[]
    for i in range(4):
        margins=[(q[4+i]-q[i],other[i]-other[4+i]) for q,other in results]
        stats.append(dict(both=sum(u>0 and v>0 for u,v in margins),
                correct=sum((u>0)+(v>0) for u,v in margins),
                diffs=sum(u+v>1e-10 for u,v in margins),ties=sum(abs(u+v)<=1e-10 for u,v in margins),
                reverse=sum(u+v< -1e-10 for u,v in margins),
                mean_interaction=sum(u+v for u,v in margins)/len(margins)))
    return stats


def main():
    start=cpu()
    src=hashes([HERE/'rank.py',HERE/'tests/rank.cpp',RES/'recall.json'])
    data=load('recall')
    verify(data['sources'])
    build('rank',HERE/'tests/rank.cpp')
    cases=OUT/'cases.jsonl'
    assert digest(cases)==data['audit']['sha256']
    items=list(map(json.loads,cases.read_text().splitlines()))
    with TemporaryDirectory(dir=OUT) as folder:
        path=Path(folder)/'options'
        with path.open('wb') as f:
            for a in items:
                for j,body in enumerate(a['body']):
                    for key in (a['key'],a['other']):
                        query=a['paraphrase'].replace(a['key'],key)
                        s=(body+query).encode()
                        f.write(struct.pack('<I',len(s))+s+(a['answers'][j]+a['distractor']).encode())
        def task(s,core):
            w=OUT/f'{s}.model'
            assert digest(w)==load('fit')['trials'][SEEDS.index(s)]['sha']
            lines=run(core,'./rank',*frozen(s),w,path).splitlines()
            assert len(lines)==1536
            docs=[[list(map(float,line.split())) for line in lines[i:i+2]] for i in range(0,len(lines),2)]
            assert all(len(x)==8 for pair in docs for x in pair)
            return dict(seed=s,docs=docs)
        results=parallel(task,SEEDS)
    stats=[dict(seed=t['seed'],scores=rates(t['docs'])) for t in results]
    for t in stats: print(t['seed'],[(x['both'],x['diffs'],x['ties']) for x in t['scores']])
    out=RES/'rank.json.gz'
    out.write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0))
    save('rank',dict(sha=digest(out),trials=stats,sources=src,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
