from pathlib import Path
import sys
HERE17=Path(__file__).resolve().parent
A16=HERE17.parent/'a16-repeat'
sys.path.insert(0,str(A16))
from support import *
THIS=HERE17
WORK=ROOT/'.runtime/a17'
LOG=THIS/'results'
WORK.mkdir(exist_ok=True,mode=0o700)
LOG.mkdir(exist_ok=True)


def get17(name):
    return read(LOG/(name+'.json'))


def put17(name,d):
    (LOG/(name+'.json')).write_text(json.dumps(d,indent=1)+'\n')


def compile17(name):
    raw=(A08/'src/model.hpp').read_text()
    assert (OLD/'model.hpp').read_text()==raw.replace('n>16*M','n>80*M').replace('h[2]>M','h[2]>=16*M')
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    '-I',OLD,'-I',A11/'src','-I',COMMON,'-I',A15/'src','-I',A16/'src',
                    THIS/f'src/{name}.cpp','-o',WORK/name],check=True)


def src17(*files):
    return sources(THIS/'PLAN.md',THIS/'lib.py',THIS/'src/cue.hpp',COMMON/'tree.hpp',
                   A15/'common.py',A16/'support.py',RESULT/'summary.json',*files)


def base17(s):
    return [*inputs(s)[1:3],OUT/f'{s}.long']


def fit17(s,core,modes=2,folder=WORK):
    raw,_,_,cal=inputs(s)
    nums=list(map(int,run(core,WORK/'train',*base17(s),raw,cal,folder/str(s),modes).split()))
    assert nums[5]<6*1024**2 and len(nums)==8+5*modes
    nets={}
    for i,arm in enumerate(['far','near'][:modes]):
        f=folder/f'{s}.{arm}'
        assert f.stat().st_size==(8<<20)+4
        with f.open('rb') as h:
            h.seek(-4,2)
            assert list(h.read())==nums[8+5*i:12+5*i]
        nets[arm]=dict(sha=digest(f),size=f.stat().st_size,shifts=nums[8+5*i:12+5*i],active=nums[12+5*i])
    return dict(seed=s,ns=nums[:5],peak=nums[5],lookup=nums[6],extra=nums[7],nets=nets)
