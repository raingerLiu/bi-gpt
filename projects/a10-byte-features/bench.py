"""Refit separately at the primary budget, then sample from the scored copies."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json, sys
from train import (HERE, RES, OUT, OLD, TRAIN, ROOT, A08, COMMON, ARMS, SEEDS, cpu, run, build,
                   hashes, verify, digest, fit, load, save)

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct

CPU=23
N=10**7
S=900


def main():
    start=cpu()
    training=load('fit')
    verify(training['sources'])
    corpus=TRAIN/f'{S}.all'
    assert digest(corpus)==load('data')['pools'][str(S)]
    archived=training['trials'][SEEDS.index(S)]
    assert archived['seed']==S
    src=hashes([HERE/'bench.py',HERE/'src/generate.cpp',A08/'src/generate.cpp',COMMON/'utf8.hpp',
                RES/'fit.json',OLD/'results/bench.json',ROOT/'shared/evaluation/grade.py',
                *[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('fit',HERE/'src/fit.cpp')
    build('original',A08/'src/generate.cpp')
    build('extended',HERE/'src/generate.cpp')
    models={}
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        prompt=work/'prompt'
        dst=work/'generated'
        stream=corpus.read_bytes()
        prompt.write_bytes(stream[:32])

        def sample(arm,n):
            ckpt=OUT/f'{S}.{arm}.644'
            assert digest(ckpt)==models[arm]['sha']
            cmd='./original' if arm=='raw' else './extended'
            elapsed,forced=map(int,run(CPU,cmd,ckpt,prompt,n,dst).split())
            raw=dst.read_bytes()
            assert len(raw)==n and raw.decode().encode()==raw
            return raw,dict(sha=digest(dst),ns=elapsed,forced=forced)

        for arm in ARMS:
            name=f'{arm}.644'
            t=fit(CPU,S,arm,work/arm,[644])[name]
            assert t['sha']==archived['runs'][name]['sha']
            models[arm]=dict(**t,runs=[])
            sample(arm,32768)
            print('reproduced',arm,flush=True)
        for i in range(3):
            for arm in ARMS[i:]+ARMS[:i]:
                raw,r=sample(arm,N)
                models[arm]['runs'].append(r)
                if i==0:
                    models[arm]['unique8']=[len({raw[j:j+8] for j in range(a,a+32768-7)}) for a in (0,N-32768)]
                print(arm,r['ns'],flush=True)
        for m in models.values():
            assert len({r['sha'] for r in m['runs']})==1
            m['train_s']=sum(m['ns'])/1e9
            m['us']=median(r['ns'] for r in m['runs'])/1e10
            m['known_s']=m['train_s']+10*m['us']
            m['ratio']=369000000/m['known_s']
        prior=json.loads((OLD/'results/bench.json').read_text())
        assert models['raw']['runs'][0]['sha']==prior['models']['full']['runs'][0]['sha']
        answers=[]
        lower=stream.lower()
        for bank in ('base','gen'):
            for line in (ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines():
                q=json.loads(line)
                b=q['q'].encode()
                prompt.write_bytes(b'Q: '+b+b'\nA: ')
                item=dict(id=q['id'],bank=bank,overlap16=any(b[j:j+16] in stream for j in range(len(b)-15)),
                          frequency=max(lower.count(a.lower().encode()) for a in q['answers']),answers={})
                for arm in ARMS:
                    raw,_=sample(arm,64)
                    text=raw.decode()
                    answer=text.split('\n')[0]
                    item['answers'][arm]=dict(raw=text,answer=answer,hit=correct(answer,q['answers']))
                answers.append(item)
    verify(src)
    qa=RES/'qa.jsonl'
    qa.write_text(''.join(json.dumps(a)+'\n' for a in answers))
    save('bench',dict(sources=src,models=models,seed=S,n=N,cpu=CPU,qa=digest(qa),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
