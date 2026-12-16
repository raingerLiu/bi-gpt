"""Full A06 matrix. Freeze every training arm before any document scoring."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
import json, os, subprocess
from prepare import HERE, OUT, SPLITS

MODES = ('bit','set','table')
CORES = (1,5,9,13)
SOURCES = ['PLAN.md','results/pools.json','prepare.py','build.sh','run.py',
           *sorted(str(p.relative_to(HERE)) for p in (HERE/'src').iterdir() if p.suffix in ('.cpp','.hpp'))]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def invoke(cpu,*args):
    return subprocess.run(['taskset','-c',str(cpu),*map(str,args)],cwd=OUT,capture_output=True,text=True,check=True)


def fit(seed,cpu,meta):
    samples=OUT/f'{seed}.train'
    assert digest(samples)==meta['sha256']
    folder=OUT/str(seed)
    folder.mkdir(exist_ok=True)
    arms=[(m,b) for b in (64,256) for m in MODES]
    Random(seed*11).shuffle(arms)
    runs={}
    for mode,cap in arms:
        name=f'{mode}-{cap}'
        ckpt=folder/(name+'.bin')
        result=json.loads(invoke(cpu,'./train',samples,cap,MODES.index(mode),ckpt).stdout)
        assert result['bytes']==ckpt.stat().st_size<=cap*1024
        result['sha']=digest(ckpt)
        runs[name]=result
    return dict(seed=seed,group=meta['group'],cpu=cpu,runs=runs)


def measure(t,meta):
    group=t['group']
    path=OUT/f"{group}.eval"
    assert digest(path)==meta['sha256']
    for key,r in t['runs'].items():
        ckpt=OUT/str(t['seed'])/(key+'.bin')
        assert digest(ckpt)==r['sha']
        p=invoke(t['cpu'],'./evaluate',ckpt,path)
        docs=[[int(a),float(b),int(c)] for a,b,c in (line.split() for line in p.stdout.splitlines())]
        assert len(docs)==meta['docs'] and sum(n for n,_,_ in docs)==meta['size']
        r.update(docs=docs,score_ns=int(p.stderr),bpb=sum(v for _,v,_ in docs)/meta['size'])
        assert digest(ckpt)==r['sha']
    return t


def main():
    os.umask(0o077)
    subprocess.run(['bash','build.sh'],cwd=HERE,check=True)
    meta=json.loads((HERE/'results/pools.json').read_text())
    assert meta['source']==digest(HERE/'prepare.py')
    seeds=sum([list(g) for g in SPLITS.values()],[])
    sources={name:digest(HERE/name) for name in SOURCES}
    def train_stride(i):
        return [fit(s,CORES[i],meta['seeds'][str(s)]) for s in seeds[i::len(CORES)]]
    def score_stride(items):
        return [measure(t,meta['datasets'][t['group']]) for t in items]
    with ThreadPoolExecutor(len(CORES)) as ex:
        parts=list(ex.map(train_stride,range(len(CORES))))
        print("trained",len(seeds)*6,flush=True)
        trials=sorted(sum(ex.map(score_stride,parts),[]),key=lambda t:t['seed'])
    assert all(h==digest(HERE/f) for f,h in sources.items())
    out={'sources':sources,'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
         'trials':trials}
    (HERE/'results/matrix.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print("scored",len(trials)*6,flush=True)


if __name__=='__main__':
    main()
