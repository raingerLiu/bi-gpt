"""Fit all three arms on every pool, matching frozen serialized size."""
from concurrent.futures import ThreadPoolExecutor
import json, os, resource, subprocess, time
from prepare import HERE, OLD, OUT, RES, ROOT, SEEDS, TRAIN, digest

A08=HERE.parent/'a08-scale'
COMMON=HERE.parent/'a06-byte-gates/src'
CORES=(1,5,9)
ARMS=('raw','shuffle','shared')
CAPS=(128,644,1536)


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def load(key):
    return json.loads((RES/f'{key}.json').read_text())


def save(key,out):
    (RES/f'{key}.json').write_text(json.dumps(out,indent=1)+'\n')


def build(name,source):
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',HERE/'src','-I',A08/'src','-I',COMMON,source,'-o',OUT/name],check=True)


def run(core,*args):
    return subprocess.run(['taskset','-c',str(core),*map(str,args)],cwd=OUT,check=True,
                          stdout=subprocess.PIPE,text=True).stdout


def hashes(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def verify(src):
    for name,h in src.items():
        assert digest(ROOT/name)==h,name


def parallel(fn):
    def work(i):
        return [fn(s,CORES[i]) for s in SEEDS[i::len(CORES)]]
    with ThreadPoolExecutor(len(CORES)) as ex:
        return sorted(sum(ex.map(work,range(len(CORES))),[]),key=lambda t:t['seed'])


def fit(core,seed,arm,prefix,caps):
    log=run(core,'./fit',TRAIN/f'{seed}.all',ARMS.index(arm),seed,prefix,*caps)
    out={}
    for cap,line in zip(caps,log.splitlines(),strict=True):
        k,prep,features,train,export,peak=map(int,line.split())
        path=OUT/f'{prefix}.{cap}'
        assert cap==k and path.stat().st_size<=cap*1024
        if cap==644: assert path.stat().st_size==cap*1024
        out[f'{arm}.{cap}']=dict(sha=digest(path),size=path.stat().st_size,
                                ns=[prep,features,train,export],peak=peak)
    return out


def main():
    os.umask(0o077)
    start=cpu()
    data=load('data')
    assert data['plan']==digest(HERE/'PLAN.md') and data['script']==digest(HERE/'prepare.py')
    src=hashes([HERE/p for p in ('train.py','src/features.hpp','src/fit.cpp','src/predict.hpp',
                                 'tests/codebook.cpp','results/data.json')]+
               [COMMON/'common.hpp',COMMON/'tree.hpp',A08/'src/model.hpp',OLD/'results/fit.json'])
    old={t['seed']:t['full']['sha'] for t in json.loads((OLD/'results/fit.json').read_text())['trials']}
    build('fit',HERE/'src/fit.cpp')
    build('book',HERE/'tests/codebook.cpp')

    def task(s,core):
        path=TRAIN/f'{s}.all'
        assert digest(path)==data['pools'][str(s)]
        books=dict(zip(('shared','shuffle'),run(core,'./book',path,s).splitlines(),strict=True))
        runs={}
        idx=(s+s//3)%3
        for arm in ARMS[idx:]+ARMS[:idx]:
            result=fit(core,s,arm,f'{s}.{arm}',CAPS)
            if arm=='raw':
                assert result['raw.644']['sha']==old[s]
            else:
                for cap in CAPS:
                    assert (OUT/f'{s}.{arm}.{cap}').read_bytes()[-256:].hex()==books[arm]
            runs.update(result)
            print(s,arm,round(sum(result[f'{arm}.1536']['ns'])/1e9,2),flush=True)
        assert digest(path)==data['pools'][str(s)]
        return dict(seed=s,core=core,runs=runs,books=books)

    trials=parallel(task)
    verify(src)
    save('fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start,
                    compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]))


if __name__=='__main__':
    main()
