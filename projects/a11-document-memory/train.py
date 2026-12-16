"""Learn only on independent A09 calibration streams and freeze before scoring."""
from concurrent.futures import ThreadPoolExecutor
import json, os, resource, subprocess, time
from prepare import HERE, OUT, ROOT, RES, OLD, TRAIN, DEV, SEEDS, digest

COMMON=HERE.parent/'a06-byte-gates/src'
CORES=(1,5,9)
A08=HERE.parent/'a08-scale/src'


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


TREES={'wide':'w.512','single':'w.644','full':'full.644'}


def learn(core,tree,s,path):
    log=run(core,'./learn',tree,TRAIN/f'{s}.cal',path)
    read,train,export,peak,matched,events,fixed,state,reader,*hist=map(int,log.split())
    assert len(hist)==22 and fixed==hist[6:].index(min(hist[6:]))
    assert state+reader+path.stat().st_size+tree.stat().st_size<=644*1024
    return dict(sha=digest(path),ns=[read,train,export],peak=peak,matched=matched,events=events,
                fixed=fixed,state=state,reader=reader,changes=hist[:6],costs=hist[6:])


def check(s,record,data,old):
    assert record['seed']==s
    for k,suffix in TREES.items():
        assert digest(TRAIN/f'{s}.{suffix}')==record[k]['sha']
    for k in ('base','cal','all'):
        assert digest(TRAIN/f'{s}.{k}')==old['seeds'][str(s)][k]
    assert data['pools'][str(s)]==old['seeds'][str(s)]['all']


def main():
    os.umask(0o077)
    start=cpu()
    data=load('data')
    old=json.loads((OLD/'results/data.json').read_text())
    trees=json.loads((OLD/'results/fit.json').read_text())
    verify(trees['sources'])
    assert data['plan']==digest(HERE/'PLAN.md') and data['script']==digest(HERE/'prepare.py')
    assert data['old']==digest(OLD/'results/data.json')
    src=hashes([HERE/p for p in ('train.py','src/learn.cpp','src/memory.hpp','src/probe.cpp','results/probe.txt',
                                  'results/data.json')]+[COMMON/'common.hpp',COMMON/'tree.hpp',A08/'model.hpp',
                                  OLD/'results/fit.json',HERE.parent/'a10-byte-features/results/data.json'])
    build('learn',HERE/'src/learn.cpp')
    def task(s,core):
        r=trees['trials'][SEEDS.index(s)]
        check(s,r,data,old)
        result=learn(core,TRAIN/f'{s}.w.512',s,OUT/f'{s}.gate')
        print(s,result['fixed'],result['matched'],flush=True)
        return dict(seed=s,core=core,**result)
    trials=parallel(task,SEEDS)
    verify(src)
    save('fit',dict(sources=src,trials=trials,cpu_ns=cpu()-start,
                    compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]))


if __name__=='__main__':
    main()
