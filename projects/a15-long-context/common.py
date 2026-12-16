from pathlib import Path
import os,sys,json,subprocess,resource,time
from hashlib import file_digest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
OUT=ROOT/'.runtime/a15'
A14=HERE.parent/'a14-memory-scale'
OLD=ROOT/'.runtime/a14'
CAL=ROOT/'.runtime/a09'
A11=HERE.parent/'a11-document-memory'
A08=HERE.parent/'a08-scale'
COMMON=HERE.parent/'a06-byte-gates/src'
SEEDS=tuple(range(900,904))
ARMS=['big','small','long','short','wrong','null']
WIDTH={'short':7,'long':11}
OUT.mkdir(exist_ok=True,mode=0o700)
RES.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def load(name):
    return read(RES/(name+'.json'))


def save(name,v):
    (RES/(name+'.json')).write_text(json.dumps(v,indent=1)+'\n')


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def hashes(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def verify(src):
    for k,h in src.items():assert digest(ROOT/k)==h,k


def build(name,file=None):
    raw=(A08/'src/model.hpp').read_text()
    assert (OLD/'model.hpp').read_text()==raw.replace('n>16*M','n>80*M').replace('h[2]>M','h[2]>=16*M')
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',OLD,'-I',A11/'src','-I',COMMON,'-I',HERE/'src',
                    file or HERE/f'src/{name}.cpp','-o',OUT/name],check=True)


def run(core,*argv):
    return subprocess.check_output(['taskset','-c',str(core),*map(str,argv)],cwd=OUT,text=True)


def inputs(s):
    return [OLD/f'{s}.64.base',OLD/f'{s}.64.4096.tree',OLD/f'{s}.64.4096.gate',CAL/f'{s}.cal']


def validate(s):
    data=read(A14/'results/data.json')['pools'][str(s)]
    fit=read(A14/'results/fit.json')
    verify(fit['sources'])
    runs=next(t for t in fit['trials'] if t['seed']==s and t['mb']==64)['runs']
    assert digest(inputs(s)[0])==data['levels']['64']['base'] and digest(inputs(s)[3])==data['cal']
    for c in ('4096','8192'):
        for k in ('tree','gate'):assert digest(OLD/f'{s}.64.{c}.{k}')==runs[c][k]['sha']
    return runs


def train(core,s,name,folder=OUT,control=True,paths=None):
    out=folder/f'{s}.{name}'
    shuffle=control and name=='long'
    nums=list(map(int,run(core,'./learn',WIDTH[name],*(paths or inputs(s)),out,
                           'shuffle' if shuffle else 'none').split()))
    assert len(nums)==9+shuffle and nums[-2]<=6*1024**2
    assert out.stat().st_size+nums[-1]<=4*1024**2
    files={name:digest(out)}
    if shuffle:
        for k in ['wrong','null']:files[k]=digest(Path(f'{out}.{k}'))
    return dict(sha=files,unique=nums[0],kept=nums[1],matched=nums[2:-6],ns=nums[-6:-3],
                control_ns=nums[-3],peak=nums[-2],state=nums[-1],size=out.stat().st_size)
