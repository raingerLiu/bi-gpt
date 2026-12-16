from pathlib import Path
import sys
HERE28=Path(__file__).resolve().parent
A27=HERE28.parent/'a27-question-path'
sys.path.insert(0,str(A27))
from lib27 import *
W28=ROOT/'.runtime/a28'
W28.mkdir(mode=0o700,exist_ok=True)
R28=HERE28/'results'
def record(k,v):(R28/f'{k}.json').write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def read28(k):return json.loads((R28/f'{k}.json').read_text())
def sources28(*p):return sources(*model_files(),HERE28/'kit28.py',HERE28/'PLAN.md',RES/'full.json',*p)
def compile28(name):
    p=setup('many')
    build(W28/name,HERE28/'src'/f'{name}.cpp',('-I'+str(p),))
def baseline():
    args=model_args('many')
    return [*args[:3],args[-1]]
