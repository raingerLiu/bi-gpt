"""Independently retrain the specified models, verify frozen hashes, generate and grade."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import json, sys
from prepare import M
from fit import HERE, ROOT, A06SRC, OUT, RES, cpu, build, load, hashes, digest, verify, invoke

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct

CORE=23
N=10**7
MODELS=('near.512','wide.512','wide.2048')


def main():
    start=cpu()
    fit=load('fit')
    verify(fit['sources'])
    seed=fit['trials'][0]
    assert seed['seed']==810
    train=OUT/'810.stream'
    assert digest(train)==load('data')['seeds']['810']['stream']
    corpus=train.read_bytes()
    assert len(corpus.replace(bytes(8),b''))==8*M
    src=hashes([HERE/'bench.py',HERE/'src/generate.cpp',A06SRC/'utf8.hpp',RES/'fit.json',
                ROOT/'shared/evaluation/grade.py',*[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('generate','src/generate.cpp')
    build('refit','src/fit.cpp')
    models={}
    with TemporaryDirectory(dir=OUT) as tmp:
        work=Path(tmp)
        prompt=work/'prompt'
        dst=work/'generated'

        def sample(key,n):
            ckpt=OUT/f'810.{key}'
            assert digest(ckpt)==models[key]['sha']
            elapsed,forced=map(int,invoke(CORE,'./generate',ckpt,prompt,n,dst).split())
            raw=dst.read_bytes()
            assert len(raw)==n and raw.decode().encode()==raw
            return raw,dict(sha=digest(dst),ns=elapsed,forced=forced)

        prompt.write_bytes(corpus[:32])
        for key in MODELS:
            arm,cap=key.split('.')
            log=invoke(CORE,'./refit',train,3 if arm=='near' else 7,8,'stream',work/arm,cap)
            k,prep,ns,save,peak=map(int,log.split())
            sha=digest(work/key)
            assert sha==seed['runs'][key]['sha'] and k==int(cap)
            models[key]=dict(sha=sha,train_ns=[prep,ns,save],peak=peak,runs=[])
            sample(key,32768)
            print('verified',key,flush=True)
        for j in range(3):
            for key in MODELS[j:]+MODELS[:j]:
                m=models[key]
                raw,log=sample(key,N)
                m['runs'].append(log)
                if not j:
                    m['unique8']=[len({raw[k:k+8] for k in range(a,a+32768-7)}) for a in (0,N-32768)]
                print(key,log['ns'],flush=True)
        for key,m in models.items():
            assert len({r['sha'] for r in m['runs']})==1
            m['us']=median(r['ns'] for r in m['runs'])/N/1000
            m['known_s']=sum(m['train_ns'])/1e9+10*m['us']
            m['ratio']=369000000/m['known_s']
        answers=[]
        lower=corpus.lower()
        for bank in ('base','gen'):
            for line in (ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines():
                q=json.loads(line)
                b=q['q'].encode()
                prompt.write_bytes(b'Q: '+b+b'\nA: ')
                result=dict(id=q['id'],bank=bank,overlap16=any(b[i:i+16] in corpus for i in range(len(b)-15)),
                            frequency=max(lower.count(a.lower().encode()) for a in q['answers']),answers={})
                for key in MODELS:
                    response,_=sample(key,64)
                    text=response.decode()
                    answer=text.split('\n')[0]
                    result['answers'][key]=dict(raw=text,answer=answer,hit=correct(answer,q['answers']))
                answers.append(result)
    verify(src)
    qa=RES/'qa.jsonl'
    qa.write_text(''.join(json.dumps(a)+'\n' for a in answers))
    report=dict(cpu=CORE,models=models,n=N,sources=src,qa=digest(qa),cpu_ns=cpu()-start)
    (RES/'bench.json').write_text(json.dumps(report,indent=1)+'\n')
    print(report['cpu_ns'])


if __name__=='__main__':
    main()
