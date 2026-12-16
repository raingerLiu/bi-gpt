"""Same-checkpoint single-core benchmark. Compare prompt variation at fixed RNG."""
import json, statistics, sys
from tempfile import TemporaryDirectory
from run import HERE, ROOT, PREV, DATA, RES, OUT, digest, invoke, usage, sources

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct


def main():
    start=usage()
    matrix=json.loads((RES/'matrix.json').read_text())
    seed=matrix['trials'][0]
    assert sources()==matrix['sources'] and seed['seed']==600
    train=(DATA/'600.train').read_bytes()
    rows=[train[i:i+96] for i in range(0,len(train),96)]
    pieces={row[j:j+16] for row in rows for j in range(81)}
    models=('local','match','more')
    n=10**7
    results=dict(matrix=digest(RES/'matrix.json'),script=digest(HERE/'generate.py'),cpu=23,n=n,runs={},qa={})
    with TemporaryDirectory(dir=OUT) as tmp:
        source=Path(tmp)/'prompt'
        out=Path(tmp)/'bytes'

        def sample(arm,prompt,length):
            source.write_bytes(prompt)
            path=OUT/f'600.{arm}'
            assert digest(path)==seed['runs'][arm]['sha']
            elapsed,forced=map(int,invoke(23,'./generate',path,source,length,out).split())
            raw=out.read_bytes()
            assert len(raw)==length and raw.decode().encode()==raw
            return raw,dict(ns=elapsed,forced=forced,sha=digest(out))

        for key in models:
            sample(key,train[:32],32768)
            results['runs'][key]=dict(sha=seed['runs'][key]['sha'],times=[])
        for i in range(3):
            for key in models[i:]+models[:i]:
                raw,info=sample(key,train[:32],n)
                r=results['runs'][key]
                r['times'].append(info)
                if i==0:
                    r.update(codepoints=len(raw.decode()),distinct=len(set(raw)),
                             unique8=[len({raw[j:j+8] for j in range(a,a+32768-7)}) for a in [0,n-32768]])
                print(key,info,flush=True)
        for key in models:
            r=results['runs'][key]
            assert len({v['sha'] for v in r['times']})==1
            r['us']=statistics.median(v['ns'] for v in r['times'])/1e10
            r['train_s']=sum(seed['runs'][key]['ns'])/1e9
            r['known_s']=r['train_s']+10*r['us']
            r['ratio']=369000000/r['known_s']
        assert results['runs']['local']['times'][0]['sha']==json.loads((PREV/'results/text.json').read_text())['runs'][0]['sha']
        for bank in ('base','gen'):
            questions=[json.loads(line) for line in (ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()]
            answers=[]
            for q in questions:
                question=q['q'].encode()
                raw,_=sample('match',b'Q: '+question+b'\nA: ',64)
                answer=raw.split(b'\n')[0].decode()
                answers.append(dict(id=q['id'],raw=raw.decode(),answer=answer,correct=correct(answer,q['answers']),
                    overlap16=any(question[j:j+16] in pieces for j in range(len(question)-15)),
                    entity_count=max(sum(row.lower().count(a.lower().encode()) for row in rows) for a in q['answers'])))
            (RES/f'{bank}.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
            results['qa'][bank]=dict(n=len(answers),hits=sum(a['correct'] for a in answers),
                distinct=len({a['answer'] for a in answers}),overlap16=sum(a['overlap16'] for a in answers),
                rare=sum(a['entity_count']<20 for a in answers))
    results['cpu_ns']=usage()-start
    (RES/'text.json').write_text(json.dumps(results,indent=1)+'\n')
    print(results['qa'])


if __name__=='__main__':
    from pathlib import Path
    main()
