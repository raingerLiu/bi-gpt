from pathlib import Path
import sys
NODE=Path(__file__).resolve().parent
A15=NODE.parent/'a15-long-context'
sys.path.insert(0,str(A15))
from common import *
import common

DIR=ROOT/'.runtime/a16'
RESULT=NODE/'results'
DIR.mkdir(exist_ok=True,mode=0o700)
RESULT.mkdir(exist_ok=True)


def get(name):
    return read(RESULT/f'{name}.json')


def put(name,r):
    (RESULT/f'{name}.json').write_text(json.dumps(r,indent=1)+'\n')


def compile_node(name):
    raw=(A08/'src/model.hpp').read_text()
    assert (OLD/'model.hpp').read_text()==raw.replace('n>16*M','n>80*M').replace('h[2]>M','h[2]>=16*M')
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',OLD,'-I',A11/'src','-I',COMMON,'-I',A15/'src',
                    NODE/f'src/{name}.cpp','-o',DIR/name],check=True)


def sources(*files):
    return hashes([NODE/'PLAN.md',NODE/'support.py',NODE/'src/repeat.hpp',A15/'src/long.hpp',
                   RES/'fit.json',RES/'bench.json',*files])


def check(s):
    models=validate(s)
    fit=load('fit')
    verify(fit['sources'])
    for d in fit['trials'][str(s)].values():
        for k,v in d['sha'].items():
            assert digest(OUT/f'{s}.{"long." if k in ("wrong","null") else ""}{k}')==v
    if s==900:
        m=load('bench')['models']['long']['train']
        for role in ('tree','gate'):assert m[role]['sha']==models['4096'][role]['sha']
        assert m['table']['sha']['long']==digest(OUT/'900.long')
