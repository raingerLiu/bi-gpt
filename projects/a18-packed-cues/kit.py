import sys
from pathlib import Path
P=Path(__file__).resolve().parent
A17=P.parent/'a17-distant-cues'
sys.path.insert(0,str(A17))
from lib import *

OUT18=ROOT/'.runtime/a18'
OUT18.mkdir(exist_ok=True,mode=0o700)
R=P/'results'
R.mkdir(exist_ok=True)


def read18(k):
    return read(R/f'{k}.json')


def save18(k,v):
    (R/f'{k}.json').write_text(json.dumps(v,indent=1)+'\n')


def src18(*files):
    return src17(A17/'src/train.cpp',P/'PLAN.md',P/'kit.py',P/'src/pack.hpp',*files)


def build18(name):
    raw=(A08/'src/model.hpp').read_text()
    assert (OLD/'model.hpp').read_text()==raw.replace('n>16*M','n>80*M').replace('h[2]>M','h[2]>=16*M')
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',OLD,'-I',A11/'src','-I',COMMON,'-I',A15/'src','-I',A16/'src','-I',A17/'src',
                    P/f'src/{name}.cpp','-o',OUT18/name],check=True)


def check17(s,trial):
    check(s)
    assert trial['seed']==s
    for k,v in trial['nets'].items():assert digest(WORK/f'{s}.{k}')==v['sha']


def pack(s,core,folder=WORK,target=OUT18):
    p=target/f'{s}.pack'
    ns,header,lut,features=map(int,run(core,OUT18/'pack',folder/f'{s}.near',folder/f'{s}.far',p).split())
    assert p.stat().st_size==(8<<20)+8
    return dict(sha=digest(p),ns=ns,header=header,lut=lut,features=features)
