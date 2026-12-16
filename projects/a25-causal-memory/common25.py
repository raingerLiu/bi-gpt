from pathlib import Path
import sys,subprocess,os,time,resource,gzip,struct,json,hashlib
from collections import defaultdict,Counter
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
D=ROOT/'.runtime/a25'
R=P/'results'
DATA=ROOT/'.runtime/a21/final.bin'
MAP=P.parent/'a21-clean-evidence/results/final-map.gz'
TRAIN_SHA='3867ba4a7ada5c911c65365aa138ae7a2d7d10f6b466d74c9df8de683ea8058e'
SRC={i:next(P.parent.glob(f'a{i:02}-*'))/'src' for i in (6,8,11,15,16,17,18)}
M=1<<20
SEP=bytes(8)
D.mkdir(mode=0o700,exist_ok=True)
R.mkdir(exist_ok=True)
def cpu():
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((u.ru_utime+u.ru_stime)*1e9)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bind(*paths):return {str(p.relative_to(ROOT)):digest(p) for p in [P/'common25.py',*paths]}
def verify(s):
    for p,h in s.items():assert digest(ROOT/p)==h,p
def save(name,v):(R/f'{name}.json').write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def load(name):return json.loads((R/f'{name}.json').read_text())
def check(name,*paths):
    v=load(name)
    verify(v['sources'])
    for p in paths:assert v['files'][p]==digest(D/p),p
    return v
def files(*names):return {k:digest(D/k) for k in names}
def compile25(name,path=None,flags=()):
    inc=[D,P/'src',*(SRC[j] for j in (6,11,15,16,17,18))]
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',*flags,
                    *['-I'+str(p) for p in inc],path or P/'src'/f'{name}.cpp','-o',D/name],check=True)
def run(core,exe,*args):
    return subprocess.check_output(['taskset','-c',str(core),D/exe,*map(str,args)],text=True,cwd=D)
def adapted():
    text=(SRC[8]/'model.hpp').read_text()
    assert text.count('n>16*M')==text.count('h[2]>M')==1
    (D/'model.hpp').write_text(text.replace('n>16*M','n>80*M').replace('h[2]>M','h[2]>=16*M'))
