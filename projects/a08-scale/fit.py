"""Fit the entire controlled matrix before scoring."""
from concurrent.futures import ThreadPoolExecutor
import json, os, resource, subprocess, time
from prepare import HERE, OUT, ROOT, RES, AUDIT, A06, SEEDS, digest

CORES=(1,5,9)
A06SRC=HERE.parent/'a06-byte-gates/src'
JOBS={'short':(3,1,'short',[128]),'small':(3,1,'stream',[128]),
      'near':(3,8,'stream',[128,512,2048]),'wide':(7,8,'stream',[128,512,2048])}


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def load(name):
    return json.loads((RES/(name+'.json')).read_text())


def build(name,path):
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-Wall','-Wextra','-Werror',
                    '-I',A06SRC,'-I',HERE/'src',HERE/path,'-o',OUT/name],check=True)


def invoke(core,*args):
    return subprocess.run(['taskset','-c',str(core),*map(str,args)],cwd=OUT,check=True,
                          stdout=subprocess.PIPE,text=True).stdout


def hashes(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def verify(src):
    for name,h in src.items():
        assert digest(ROOT/name)==h,name


def run(seed,core,meta):
    runs={}
    for name in ('short','small',*(['near','wide'] if seed%2==0 else ['wide','near'])):
        width,mb,kind,caps=JOBS[name]
        path=OUT/f'{seed}.{kind}'
        assert digest(path)==meta[kind]
        log=invoke(core,'./fit',path,width,mb,kind,f'{seed}.{name}',*caps)
        for cap,line in zip(caps,log.splitlines(),strict=True):
            k,prep,train,save,peak=map(int,line.split())
            key=f'{name}.{cap}'
            file=OUT/f'{seed}.{key}'
            size=file.stat().st_size
            assert cap==k and size<=cap*1024 and peak<3*1024**2
            runs[key]=dict(sha=digest(file),size=size,ns=[prep,train,save],kib_peak=peak)
        print(seed,name,round(train/1e9,3),size,flush=True)
    return dict(seed=seed,core=core,runs=runs)


def main():
    os.umask(0o077)
    start=cpu()
    data=load('data')
    assert data['script']==digest(HERE/'prepare.py') and data['prev']==digest(A06) and data['audit']==digest(AUDIT)
    src=hashes([HERE/p for p in ['fit.py','src/fit.cpp','src/model.hpp','PLAN.md','results/data.json']]
               +[A06SRC/'common.hpp',A06SRC/'tree.hpp'])
    build('fit','src/fit.cpp')
    def work(i):
        return [run(s,CORES[i],data['seeds'][str(s)]) for s in SEEDS[i::len(CORES)]]
    with ThreadPoolExecutor(len(CORES)) as ex:
        trials=sorted(sum(ex.map(work,range(len(CORES))),[]),key=lambda r:r['seed'])
    verify(src)
    result=dict(sources=src,trials=trials,cpu_ns=cpu()-start,
                compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    (RES/'fit.json').write_text(json.dumps(result,indent=1)+'\n')
    print('frozen',result['cpu_ns'])


if __name__=='__main__':
    main()
