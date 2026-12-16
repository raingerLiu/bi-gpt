"""Standalone retraining and generation, using hashes of scored models."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import json, sys, re
from common import *
sys.path.insert(0,str(A14))
import train as base

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer
CORE=23
N=10**7
S=900
KEYS=('long','big')
MB=64
CAP=4096


def diversity(raw):
    block=32768
    starts=[*range(0,len(raw)-block+1,block),len(raw)-block]
    scores=[len({raw[i:i+8] for i in range(a,a+block-7)}) for a in starts]
    longest=max((m.end()-m.start() for m in re.finditer(rb'(.)\1+',raw,re.S)),default=1)
    return dict(block=block,unique8=scores,longest=longest,ok=min(scores)>=(block-7)/2 and longest<1000)


def main():
    start=cpu()
    fitdata=load('fit')
    verify(fitdata['sources'])
    target=validate(S)[str(CAP)]
    prev=read(A14/'results/bench.json')
    verify(prev['sources'])
    assert digest(A14/'results/qa.jsonl')==prev['qa']
    old={q['id']:q for q in map(json.loads,(A14/'results/qa.jsonl').read_text().splitlines())}
    def verify_models():
        validate(S)
        assert digest(OUT/'900.long')==fitdata['trials']['900']['long']['sha']['long']
    verify_models()
    src=hashes([HERE/'bench.py',HERE/'src/generate.cpp',A11/'src/generate.cpp',COMMON/'utf8.hpp',
                A14/'train.py',A14/'results/bench.json',A14/'results/qa.jsonl',RES/'fit.json',
                ROOT/'shared/evaluation/grade.py',ROOT/'shared/evaluation/answer_audit.py',
                ROOT/'shared/baseline/static_table.py',*[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('read',A11/'src/generate.cpp')
    build('generate')
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        raw,_,_,cal=inputs(S)
        (work/raw.name).symlink_to(raw)
        base.OUT=work
        base.build_training()
        w=base.fit(CORE,S,MB,[CAP],'tree',work)[CAP]
        c=base.calibrate(CORE,S,MB,CAP,work)
        assert w['sha']==target['tree']['sha'] and c['sha']==target['gate']['sha']
        l=train(CORE,S,'long',work,False,[raw,work/'900.64.4096.tree',work/'900.64.4096.gate',cal])
        assert l['sha']['long']==fitdata['trials']['900']['long']['sha']['long']
        training={'long':dict(tree=w,gate=c,table=l),'big':prev['models']['on']['train']}
        models={k:dict(runs=[],train=training[k]) for k in KEYS}
        print('reproduced all hashes',flush=True)
        prompt=work/'prompt'
        dst=work/'output'

        def sample(key,length):
            cap=CAP if key=='long' else 8192
            cmd=('./generate' if key=='long' else './read',OLD/f'900.64.{cap}.tree',OLD/f'900.64.{cap}.gate')
            extra=[OUT/'900.long'] if key=='long' else []
            elapsed,forced=map(int,run(CORE,*cmd,prompt,length,dst,*extra).split())
            raw=dst.read_bytes()
            assert len(raw)==length and raw.decode().encode()==raw
            return raw,dict(sha=digest(dst),ns=elapsed,forced=forced)

        prompt.write_bytes(inputs(S)[0].read_bytes()[:32])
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
        assert models['big']['runs'][0]['sha']==prev['models']['on']['runs'][0]['sha']
        answers=[]
        audit={}
        for bank in ('base','gen'):
            questions=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
            responses={k:{} for k in KEYS}
            for q in questions:
                b=q['q'].encode()
                prompt.write_bytes(b'Q: '+b+b'\nA: ')
                result={**old[q['id']],'answers':{}}
                for key in KEYS:
                    response,_=sample(key,64)
                    text=response.decode()
                    if key=='big':assert text==old[q['id']]['answers']['on']['raw']
                    answer=text.split('\n')[0]
                    responses[key][q['id']]=answer
                    result['answers'][key]=dict(raw=text,answer=answer,hit=correct(answer,q['answers']))
                answers.append(result)
            responses['static']={q['id']:static_answer(q['q']) for q in questions}
            audit[bank]={k:compare(questions,v) for k,v in responses.items()}
    verify_models()
    verify(src)
    qa=RES/'qa.jsonl'
    qa.write_text(''.join(json.dumps(a)+'\n' for a in answers))
    save('bench',dict(seed=S,cpu=CORE,n=N,models=models,sources=src,qa=digest(qa),audit=audit,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
