from pathlib import Path
import sys,re,mmap
P=Path(__file__).resolve().parent
A22=P.parent/'a22-question-retrieval'
sys.path.insert(0,str(A22))
from common22 import *
D=ROOT/'.runtime/a24'
R=P/'results'
MAP=P.parent/'a21-clean-evidence/results/final-map.gz'
WORD=re.compile(rb'[a-zA-Z0-9]+')
SETS=['pilot','train','held']
def write(name,v):
    (R/(name+'.json')).write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def fetch(name):return read(R/(name+'.json'))
def make(name,src=None):
    subprocess.run(['g++','-I',A22/'src','-O3','-march=native','-Wall','-Wextra','-Werror','-std=c++17',
                    src or P/'src'/f'{name}.cpp','-o',D/name],check=True)
def invoke(core,exe,*args):
    return list(map(int,run(core,D/exe,*args).split()))
def words(x):return WORD.findall(x.lower())
def pin(stage,*files):
    v=fetch(stage)
    verify(v['sources'])
    for f in files:assert digest(D/f)==v['files'][f],f
    return v
def bind(*names):return {n:digest(D/n) for n in names}
