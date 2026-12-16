"""Replay A11 hashes before scaling, without editing archived loaders."""
from concurrent.futures import ThreadPoolExecutor
import json, os, resource, subprocess, time
from prepare import HERE, OUT, ROOT, RES, OLD, A11, TRAIN, SEEDS, LEVELS, digest

COMMON=HERE.parent/'a06-byte-gates/src'
A08=HERE.parent/'a08-scale/src'
CORES=(1,9)


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def load(name):
    return json.loads((RES/f'{name}.json').read_text())


def save(name,obj):
    (RES/f'{name}.json').write_text(json.dumps(obj,indent=1)+'\n')


def hashes(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def verify(src):
    for name,h in src.items():
        assert digest(ROOT/name)==h,name


def build(name,source):
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',OUT,'-I',A11/'src','-I',COMMON,source,'-o',OUT/name],check=True)


def build_training():
    # Reuse the exact training path, widening only the reader/CLI limits.
    raw=(A08/'model.hpp').read_text()
    assert raw.count('n>16*M')==1 and raw.count('h[2]>M')==1
    (OUT/'model.hpp').write_text(raw.replace('n>16*M','n>80*M').replace('h[2]>M','h[2]>=16*M'))
    source=(A08/'fit.cpp').read_text()
    assert source.count('mb!=1 && mb!=8')==1
    bounds=' && '.join('mb!='+str(k+i) for k in LEVELS for i in [0,1])
    (OUT/'fit.cpp').write_text(source.replace('mb!=1 && mb!=8',bounds))
    build('fit',OUT/'fit.cpp')
    build('learn',A11/'src/learn.cpp')


def run(core,*args):
    return subprocess.run(['taskset','-c',str(core),*map(str,args)],cwd=OUT,
                          check=True,stdout=subprocess.PIPE,text=True).stdout


def fit(core,s,mb,caps,role,folder=OUT):
    more=role=='single'
    path=OUT/f'{s}.{mb}.{"all" if more else "base"}'
    prefix=folder/f'{s}.{mb}.{role}'
    budgets=[c+132*more for c in caps]
    log=run(core,'./fit',path,7,mb+more,'stream',prefix,*budgets)
    out={}
    for c,cap,line in zip(caps,budgets,log.splitlines(),strict=True):
        k,prep,train,export,peak=map(int,line.split())
        ckpt=folder/f'{s}.{mb}.{c}.{role}'
        os.replace(f'{prefix}.{cap}',ckpt)
        assert k==cap and ckpt.stat().st_size<=cap*1024 and peak<=6*1024**2
        out[c]=dict(sha=digest(ckpt),size=ckpt.stat().st_size,ns=[prep,train,export],peak=peak)
    return out


def calibrate(core,s,mb,c,folder=OUT):
    tree=folder/f'{s}.{mb}.{c}.tree'
    gate=folder/f'{s}.{mb}.{c}.gate'
    line=run(core,'./learn',tree,TRAIN/f'{s}.cal',gate)
    read,learn,export,peak,matched,events,fixed,state,reader,*info=map(int,line.split())
    assert fixed==info[6:].index(min(info[6:])) and gate.stat().st_size==15360
    assert tree.stat().st_size+gate.stat().st_size+state+reader<=(c+132)*1024
    return dict(sha=digest(gate),size=gate.stat().st_size,ns=[read,learn,export],peak=peak,
                state=state+reader,matched=matched,events=events,fixed=fixed,changes=info[:6])


def main():
    os.umask(0o077)
    start=cpu()
    data=load('data')
    assert data['script']==digest(HERE/'prepare.py') and data['plan']==digest(HERE/'PLAN.md')
    old=json.loads((OLD/'results/fit.json').read_text())
    prior=json.loads((A11/'results/fit.json').read_text())
    verify(old['sources'])
    verify(prior['sources'])
    ref={t['seed']:t for t in old['trials']}
    gates={t['seed']:t['sha'] for t in prior['trials']}
    src=hashes([HERE/'train.py',RES/'data.json',HERE/'PLAN.md',A08/'fit.cpp',A08/'model.hpp',
               A11/'src/learn.cpp',A11/'src/memory.hpp',COMMON/'tree.hpp',COMMON/'common.hpp',
               OLD/'results/fit.json',A11/'results/fit.json'])
    build_training()
    trials=[]
    for mb,caps in LEVELS.items():
        def task(s,core):
            meta=data['pools'][str(s)]
            for name in ('base','all'):
                assert digest(OUT/f'{s}.{mb}.{name}')==meta['levels'][str(mb)][name]
            assert digest(TRAIN/f'{s}.cal')==meta['cal']
            runs={c:{} for c in caps}
            for role in (['tree','single'] if s%2==0 else ['single','tree']):
                result=fit(core,s,mb,caps,role)
                for c in caps: runs[c][role]=result[c]
                print(s,mb,role,round(sum(result[caps[-1]]['ns'])/1e9,2),
                      result[caps[-1]]['peak'],result[caps[-1]]['size'],flush=True)
            for c in caps:runs[c]['gate']=calibrate(core,s,mb,c)
            if mb==8:
                a=runs[512]
                assert a['tree']['sha']==ref[s]['wide']['sha'] and a['gate']['sha']==gates[s]
                assert a['single']['sha']==ref[s]['full']['sha']
            return dict(seed=s,mb=mb,core=core,runs=runs)
        available=int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0])
        workers=2 if available>2*(mb+1)*65536+3*1024**2 else 1
        print('MiB',mb,'workers',workers,flush=True)
        def stride(i):
            return [task(s,CORES[i]) for s in SEEDS[i::workers]]
        with ThreadPoolExecutor(workers) as ex:
            trials.extend(sorted(sum(ex.map(stride,range(workers)),[]),key=lambda r:r['seed']))
        verify(src)
        result=dict(sources=src,trials=trials,cpu_ns=cpu()-start,
                    compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
        (OUT/f'fit-{mb}.json').write_text(json.dumps(result))
        print('frozen',mb,result['cpu_ns'],flush=True)
    save('fit',result)


if __name__=='__main__':
    main()
