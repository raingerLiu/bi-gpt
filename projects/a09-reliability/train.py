"""Train identical base trees and matched single-tree controls, before any scoring."""
from concurrent.futures import ThreadPoolExecutor
import json, os, resource, subprocess, time
from prepare import HERE, OUT, ROOT, RES, OLD, DEV, SEEDS, digest

COMMON=HERE.parent/'a06-byte-gates/src'
CORES=(1,5,9)
A08=OLD/'src'


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def load(name):
    return json.loads((RES/f'{name}.json').read_text())


def save(name,obj):
    (RES/f'{name}.json').write_text(json.dumps(obj,indent=1)+'\n')


def build(name,source):
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',HERE/'src','-I',A08,'-I',COMMON,source,'-o',OUT/name],check=True)


def build_fit():
    # Expand only the accepted sizes of the archived A08 command-line driver.
    source=(A08/'fit.cpp').read_text()
    assert source.count('mb!=1 && mb!=8')==1
    (OUT/'fit.cpp').write_text(source.replace('mb!=1 && mb!=8','mb!=1 && mb!=8 && mb!=9'))
    build('fit',OUT/'fit.cpp')


def run(core,*args):
    return subprocess.run(['taskset','-c',str(core),*map(str,args)],cwd=OUT,check=True,
                          stdout=subprocess.PIPE,text=True).stdout


def hashes(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def verify(src):
    for name,h in src.items():
        assert digest(ROOT/name)==h,name


def parallel(fn,items):
    def work(i):
        return [fn(s,CORES[i]) for s in items[i::len(CORES)]]
    with ThreadPoolExecutor(len(CORES)) as ex:
        return sorted(sum(ex.map(work,range(len(CORES))),[]),key=lambda r:r['seed'])


def fit(core,source,width,mb,prefix,*caps):
    lines=run(core,'./fit',source,width,mb,'stream',prefix,*caps)
    out=[]
    for cap,line in zip(caps,lines.splitlines(),strict=True):
        c,prep,train,save_ns,peak=map(int,line.split())
        file=OUT/f'{prefix}.{cap}'
        assert cap==c and file.stat().st_size==cap*1024
        out.append(dict(sha=digest(file),size=file.stat().st_size,ns=[prep,train,save_ns],peak=peak))
    return out


def main():
    os.umask(0o077)
    start=cpu()
    data=load('data')
    assert data['script']==digest(HERE/'prepare.py') and data['a08']==digest(OLD/'results/data.json')
    archive=json.loads((OLD/'results/fit.json').read_text())
    verify(archive['sources'])
    old={t['seed']:t['runs'] for t in archive['trials']}
    src=hashes([HERE/'train.py',RES/'data.json',OLD/'results/fit.json',HERE/'PLAN.md',
                A08/'fit.cpp',A08/'model.hpp',COMMON/'common.hpp',COMMON/'tree.hpp'])
    build_fit()

    def task(s,core):
        for name in ('base','all','cal'):
            assert digest(OUT/f'{s}.{name}')==data['seeds'][str(s)][name]
        short,=fit(core,f'{s}.base',3,8,f'{s}.n',128)
        wide,single=fit(core,f'{s}.base',7,8,f'{s}.w',512,644)
        full,=fit(core,f'{s}.all',7,9,f'{s}.full',644)
        if s in DEV:
            assert short['sha']==old[s]['near.128']['sha'] and wide['sha']==old[s]['wide.512']['sha']
        print('frozen',s,flush=True)
        return dict(seed=s,core=core,short=short,wide=wide,single=single,full=full)

    trials=parallel(task,SEEDS)
    verify(src)
    save('fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start,
                    compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]))


if __name__=='__main__':
    main()
