"""Standalone retraining and generation, using hashes of scored models."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import json, sys, re
from train import (HERE, A08, COMMON, ROOT, OUT, RES, SEEDS, OLD, TRAIN, cpu, build, build_fit, load,
                   save, hashes, digest, verify, run, fit, check, learn, learn_prior, A11, A12, frozen)

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer
CORE=23
N=10**7
S=900
KEYS=('span','base')


def diversity(raw):
    block=32768
    starts=[*range(0,len(raw)-block+1,block),len(raw)-block]
    scores=[len({raw[i:i+8] for i in range(a,a+block-7)}) for a in starts]
    longest=max((m.end()-m.start() for m in re.finditer(rb'(.)\1+',raw,re.S)),default=1)
    return dict(block=block,unique8=scores,longest=longest,ok=min(scores)>=(block-7)/2 and longest<1000)


def main():
    start=cpu()
    data,fitdata=load('data'),json.loads((A12/'results/fit.json').read_text())
    verify(fitdata['sources'])
    trees=json.loads((OLD/'results/fit.json').read_text())
    old=json.loads((OLD/'results/data.json').read_text())
    verify(trees['sources'])
    i=SEEDS.index(S)
    t,g=trees['trials'][i],fitdata['trials'][i]
    check(S,t,data,old)
    tree,prior,gate=frozen(S)
    assert digest(gate)==g['sha']
    src=hashes([HERE/'bench.py',HERE/'src/generate.cpp',A11/'src/generate.cpp',COMMON/'utf8.hpp',RES/'score.json',HERE/'src/policy.hpp',HERE/'src/span.hpp',A12/'results/fit.json',
                A11/'results/bench.json',ROOT/'shared/evaluation/grade.py',ROOT/'shared/evaluation/answer_audit.py',
                ROOT/'shared/baseline/static_table.py',*[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('read',HERE/'src/generate.cpp')
    build('base',A11/'src/generate.cpp')
    build('learn_prior',A11/'src/learn.cpp')
    build_fit()
    build('learn',A12/'src/learn.cpp')
    corpus=(TRAIN/f'{S}.all').read_bytes()
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        w,=fit(CORE,TRAIN/f'{S}.base',7,8,work/'local',512)
        c=learn_prior(CORE,work/'local.512',S,work/'gate')
        b=learn(CORE,work/'local.512',work/'gate',S,work/'model')
        assert [v['sha'] for v in (w,c,b)]==[t['wide']['sha'],digest(prior),g['sha']]
        training={'span':dict(wide=w,gate=c,extra=b),'base':dict(wide=w,gate=c)}
        models={k:dict(runs=[],train=training[k]) for k in KEYS}
        print('reproduced all hashes',flush=True)
        prompt=work/'prompt'
        dst=work/'output'

        def sample(key,length):
            cmd=('./read',tree,prior,gate) if key=='span' else ('./base',tree,prior)
            elapsed,forced=map(int,run(CORE,*cmd,prompt,length,dst).split())
            raw=dst.read_bytes()
            assert len(raw)==length and raw.decode().encode()==raw
            return raw,dict(sha=digest(dst),ns=elapsed,forced=forced)

        prompt.write_bytes(corpus[:32])
        for key in KEYS: sample(key,32768)
        outputs={}
        for i in range(3):
            for key in (KEYS if i%2==0 else KEYS[::-1]):
                raw,log=sample(key,N)
                models[key]['runs'].append(log)
                if i==0: outputs[key]=raw
                print(key,log['ns'],flush=True)
        for k,m in models.items():
            assert len({r['sha'] for r in m['runs']})==1
            m['train_s']=sum(sum(v['ns']) for v in m['train'].values())/1e9
            m['us']=median(v['ns'] for v in m['runs'])/N/1000
            m['known_s']=m['train_s']+m['us']*10
            m['ratio']=369000000/m['known_s']
            m['diversity']=diversity(outputs[k])
            print(k,min(m['diversity']['unique8']),m['diversity']['longest'],flush=True)
        assert models['base']['runs'][0]['sha']==json.loads((A11/'results/bench.json').read_text())['models']['read']['runs'][0]['sha']
        lower=corpus.lower()
        answers=[]
        audit={}
        for bank in ('base','gen'):
            questions=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
            responses={k:{} for k in KEYS}
            for q in questions:
                b=q['q'].encode()
                prompt.write_bytes(b'Q: '+b+b'\nA: ')
                result=dict(id=q['id'],bank=bank,overlap16=any(b[j:j+16] in corpus for j in range(len(b)-15)),
                            frequency=max(lower.count(a.lower().encode()) for a in q['answers']),answers={})
                for key in KEYS:
                    response,_=sample(key,64)
                    text=response.decode()
                    answer=text.split('\n')[0]
                    responses[key][q['id']]=answer
                    result['answers'][key]=dict(raw=text,answer=answer,hit=correct(answer,q['answers']))
                answers.append(result)
            responses['static']={q['id']:static_answer(q['q']) for q in questions}
            audit[bank]={k:compare(questions,v) for k,v in responses.items()}
    check(S,t,data,old)
    assert digest(gate)==g['sha']
    verify(src)
    qa=RES/'qa.jsonl'
    qa.write_text(''.join(json.dumps(a)+'\n' for a in answers))
    save('bench',dict(seed=S,cpu=CORE,n=N,models=models,sources=src,qa=digest(qa),audit=audit,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
