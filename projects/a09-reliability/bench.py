"""Independent retraining, common-random-number sampling and QA on seed 900."""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import json, sys
from train import (HERE, A08, COMMON, ROOT, OUT, RES, SEEDS, cpu, build, build_fit, load, save,
                   hashes, digest, verify, run, fit)
from calibrate import calibrate
from score import check_frozen

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct

CORE=23
N=10**7
S=900
KEYS=('gate','full')


def main():
    start=cpu()
    data,trees,gates=map(load,('data','fit','gates'))
    for r in (trees,gates): verify(r['sources'])
    i=SEEDS.index(S)
    t,g=trees['trials'][i],gates['trials'][i]
    check_frozen(S,t,g,data)
    src=hashes([HERE/'bench.py',HERE/'src/generate.cpp',A08/'generate.cpp',COMMON/'utf8.hpp',RES/'gates.json',
                ROOT/'shared/evaluation/grade.py',*[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('two',HERE/'src/generate.cpp')
    build('one',A08/'generate.cpp')
    build_fit()
    build('calibrate',HERE/'src/calibrate.cpp')
    corpus=(OUT/f'{S}.all').read_bytes()
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        n,=fit(CORE,f'{S}.base',3,8,work/'tree.n',128)
        w,=fit(CORE,f'{S}.base',7,8,work/'tree.w',512)
        c=calibrate(CORE,S,work/'tree.n.128',work/'tree.w.512',work/'tree')
        f,=fit(CORE,f'{S}.all',7,9,work/'single',644)
        assert [v['sha'] for v in (n,w,c,f)]==[v['sha'] for v in (t['short'],t['wide'],g,t['full'])]
        training={'gate':dict(near=n,wide=w,gate=c),'full':dict(full=f)}
        models={k:dict(runs=[],train=training[k]) for k in KEYS}
        print('reproduced all hashes',flush=True)
        prompt=work/'prompt'
        dst=work/'output'

        def sample(key,length):
            cmd=('./two',S) if key=='gate' else ('./one',f'{S}.full.644')
            elapsed,forced=map(int,run(CORE,*cmd,prompt,length,dst).split())
            raw=dst.read_bytes()
            assert len(raw)==length and raw.decode().encode()==raw
            return raw,dict(sha=digest(dst),ns=elapsed,forced=forced)

        prompt.write_bytes(corpus[:32])
        for key in KEYS: sample(key,32768)
        for i in range(3):
            for key in (KEYS if i%2==0 else KEYS[::-1]):
                raw,log=sample(key,N)
                models[key]['runs'].append(log)
                if i==0:
                    models[key]['unique8']=[len({raw[j:j+8] for j in range(a,a+32768-7)}) for a in (0,N-32768)]
                print(key,log['ns'],flush=True)
        for m in models.values():
            assert len({r['sha'] for r in m['runs']})==1
            m['train_s']=sum(sum(v['ns']) for v in m['train'].values())/1e9
            m['us']=median(v['ns'] for v in m['runs'])/N/1000
            m['known_s']=m['train_s']+m['us']*10
            m['ratio']=369000000/m['known_s']
        lower=corpus.lower()
        answers=[]
        for bank in ('base','gen'):
            for line in (ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines():
                q=json.loads(line)
                b=q['q'].encode()
                prompt.write_bytes(b'Q: '+b+b'\nA: ')
                result=dict(id=q['id'],bank=bank,overlap16=any(b[j:j+16] in corpus for j in range(len(b)-15)),
                            frequency=max(lower.count(a.lower().encode()) for a in q['answers']),answers={})
                for key in KEYS:
                    response,_=sample(key,64)
                    text=response.decode()
                    answer=text.split('\n')[0]
                    result['answers'][key]=dict(raw=text,answer=answer,hit=correct(answer,q['answers']))
                answers.append(result)
    check_frozen(S,t,g,data)
    verify(src)
    qa=RES/'qa.jsonl'
    qa.write_text(''.join(json.dumps(a)+'\n' for a in answers))
    save('bench',dict(seed=S,cpu=CORE,n=N,models=models,sources=src,qa=digest(qa),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
