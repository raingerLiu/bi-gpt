"""Freeze all A07 checkpoints before scoring. All paths relative to repository."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
import json, os, subprocess, resource, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=HERE.parent/'a06-byte-gates'
DATA=ROOT/'.runtime/a06'
OUT=ROOT/'.runtime/a07'
RES=HERE/'results'
CORES=(1,5,9,13)
ARMS=('local','lag','match','more')
ORDER=('local','lag','match','cut3','cut8','cut16','rotate','more')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def invoke(cpu,*args):
    p=subprocess.run(['taskset','-c',str(cpu),*map(str,args)],cwd=OUT,capture_output=True,check=True,text=True)
    return p.stdout


def usage():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((r.ru_utime+r.ru_stime)*1e9)+time.process_time_ns()


def sources():
    paths=[HERE/p for p in ['run.py','build.sh','PLAN.md','tests/delay.py']]
    paths+=list((HERE/'src').glob('*'))+list((PREV/'src').glob('*.hpp'))
    paths+=[PREV/'results'/p for p in ['pools.json','matrix.json','packed.json']]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def fit(seed,members,cpu,sha):
    i=members.index(seed)
    ids=(members+members)[i:i+4]
    arms=list(ARMS)
    Random(seed).shuffle(arms)
    runs={}
    for arm in arms:
        ckpt=OUT/f'{seed}.{arm}'
        raw=[DATA/f'{s}.train' for s in (ids if arm=='more' else [seed])]
        timing=invoke(cpu,'./fit',ARMS.index(arm)%3,ckpt,*raw)
        size=ckpt.stat().st_size
        assert size<=131072
        if arm!='more':
            # Recover the A06 header and verify every bit of the local model.
            blob=bytearray(ckpt.read_bytes()[:-200])
            blob[0:8]=bytes.fromhex('4247413603000000')
            blob[12:16]=bytes(4)
            assert sha256(blob).hexdigest()==sha
        runs[arm]=dict(sha=digest(ckpt),size=size,ns=list(map(int,timing.split())))
    return dict(seed=seed,cpu=cpu,ids=ids,runs=runs)


def score(t,pools,baseline):
    seed=t['seed']
    group=t['group']
    path=DATA/f'{group}.eval'
    meta=pools['datasets'][group]
    checkpoints=[OUT/f'{seed}.{a}' for a in ARMS]
    verify=lambda: all(digest(c)==t['runs'][a]['sha'] for a,c in zip(ARMS,checkpoints))
    assert verify() and digest(path)==meta['sha256']
    lines=invoke(t['cpu'],'./score',*checkpoints,path).splitlines()
    docs=[[int(n),*map(float,v)] for n,*v in map(str.split,lines)]
    assert len(docs)==len(baseline)==meta['docs'] and sum(d[0] for d in docs)==meta['size']
    for row,(n,bits,_) in zip(docs,baseline):
        assert len(row)==len(ORDER)+1 and n==row[0] and abs(row[1]-bits)<1e-8
    assert verify()
    t.update(docs=docs)
    return t


def main():
    os.umask(0o077)
    start=usage()
    src=sources()
    subprocess.run(['bash','build.sh'],cwd=HERE,check=True)
    tasks=invoke(1,'python3','-B',HERE/'tests/delay.py')
    (RES/'tasks.json').write_text(tasks)
    synthetic=invoke(1,'./score')
    print(synthetic,flush=True)
    (RES/'delay.txt').write_text(synthetic)
    warm=usage()
    pools=json.loads((PREV/'results/pools.json').read_text())
    packed={t['seed']:t['sha'] for t in json.loads((PREV/'results/packed.json').read_text())['trials']}
    baseline={t['seed']:t['runs']['bit-256']['docs'] for t in json.loads((PREV/'results/matrix.json').read_text())['trials']}
    groups={int(s):r['group'] for s,r in pools['seeds'].items()}
    for s,r in pools['seeds'].items():
        assert digest(DATA/f'{s}.train')==r['sha256']
    seeds=sorted(groups)
    def train_stride(i):
        out=[]
        for seed in seeds[i::len(CORES)]:
            members=[s for s in seeds if groups[s]==groups[seed]]
            t=fit(seed,members,CORES[i],packed[seed])
            t.update(group=groups[seed])
            out.append(t)
        return out
    with ThreadPoolExecutor(len(CORES)) as ex:
        parts=list(ex.map(train_stride,range(len(CORES))))
        print('frozen',len(groups)*4,flush=True)
        frozen=usage()
        trials=sorted(sum(ex.map(lambda part:[score(t,pools,baseline[t['seed']]) for t in part],parts),[]),key=lambda t:t['seed'])
    assert src==sources()
    out=dict(sources=src,order=ORDER,trials=trials,ns=[warm-start,frozen-warm,usage()-frozen],
             compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    (RES/'matrix.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print('verified',len(trials),out['ns'])


if __name__=='__main__':
    main()
