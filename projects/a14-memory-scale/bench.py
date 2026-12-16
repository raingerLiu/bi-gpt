"""Standalone retraining and generation, using hashes of scored models."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import json, sys, re
from train import (HERE, A08, COMMON, ROOT, OUT, RES, SEEDS, A11, TRAIN, cpu, build, load,
                   save, hashes, digest, verify, run, fit, calibrate)

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct
from answer_audit import compare
sys.path.insert(0,str(ROOT/'shared/baseline'))
from static_table import static_answer
CORE=23
N=10**7
S=900
KEYS=('on','single')
MB=64
CAP=8192


def diversity(raw):
    block=32768
    starts=[*range(0,len(raw)-block+1,block),len(raw)-block]
    scores=[len({raw[i:i+8] for i in range(a,a+block-7)}) for a in starts]
    longest=max((m.end()-m.start() for m in re.finditer(rb'(.)\1+',raw,re.S)),default=1)
    return dict(block=block,unique8=scores,longest=longest,ok=min(scores)>=(block-7)/2 and longest<1000)


def main():
    start=cpu()
    data,fitdata=map(load,('data','fit'))
    verify(fitdata['sources'])
    target=next(t for t in fitdata['trials'] if t['seed']==S and t['mb']==MB)['runs'][str(CAP)]
    prefix=OUT/f'{S}.{MB}.{CAP}'
    def path(suffix):
        return Path(f'{prefix}.{suffix}')
    def verify_models():
        for k,v in target.items():
            assert digest(path(k))==v['sha']
        for name in ('all','base'):
            assert digest(OUT/f'{S}.{MB}.{name}')==data['pools'][str(S)]['levels'][str(MB)][name]
        assert digest(TRAIN/f'{S}.cal')==data['pools'][str(S)]['cal']
    verify_models()
    src=hashes([HERE/'bench.py',A11/'src/generate.cpp',A08/'generate.cpp',COMMON/'utf8.hpp',RES/'fit.json',
                ROOT/'shared/evaluation/grade.py',ROOT/'shared/evaluation/answer_audit.py',
                ROOT/'shared/baseline/static_table.py',*[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('read',A11/'src/generate.cpp')
    # Quoted includes search the source directory before -I. Use the widened loader.
    (OUT/'generate.cpp').write_bytes((A08/'generate.cpp').read_bytes())
    build('full',OUT/'generate.cpp')
    corpus=(OUT/f'{S}.{MB}.all').read_bytes()
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        w=fit(CORE,S,MB,[CAP],'tree',work)[CAP]
        c=calibrate(CORE,S,MB,CAP,work)
        assert w['sha']==target['tree']['sha'] and c['sha']==target['gate']['sha']
        print('retrained tree and gate',flush=True)
        f=fit(CORE,S,MB,[CAP],'single',work)[CAP]
        assert f['sha']==target['single']['sha']
        training={'on':dict(tree=w,gate=c),'single':dict(single=f)}
        models={k:dict(runs=[],train=training[k]) for k in KEYS}
        print('reproduced all hashes',flush=True)
        prompt=work/'prompt'
        dst=work/'output'

        def sample(key,length):
            cmd=('./read',path('tree'),path('gate')) if key=='on' else ('./full',path('single'))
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
    verify_models()
    verify(src)
    qa=RES/'qa.jsonl'
    qa.write_text(''.join(json.dumps(a)+'\n' for a in answers))
    save('bench',dict(seed=S,cpu=CORE,n=N,models=models,sources=src,qa=digest(qa),audit=audit,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
