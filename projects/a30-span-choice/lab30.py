from pathlib import Path
import sys
P30=Path(__file__).resolve().parent
A29=P30.parent/'a29-free-prefix'
sys.path.insert(0,str(A29))
from kit29 import *
from prepare import putinput
W30=ROOT/'.runtime/a30'
R30=P30/'results'
W30.mkdir(mode=0o700,exist_ok=True)
def src30(*items):return sources29(P30/'lab30.py',P30/'PLAN.md',A29/'src/beam.hpp',*items)
def write30(k,v):(R30/f'{k}.json').write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def read30(k):return json.loads((R30/f'{k}.json').read_text())
def stage(k):
    r=read30(k)
    verify(r['sources'])
    return r
def zip30(k,data):
    f=R30/(k+'.gz')
    f.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    return digest(f)
def unzip30(k,sha):
    f=R30/(k+'.gz')
    assert digest(f)==sha
    return json.loads(gzip.decompress(f.read_bytes()))
def build30(name):
    p=setup('many')
    build(W30/name,P30/'src'/f'{name}.cpp',('-I'+str(p),'-I'+str(A28/'src'),'-I'+str(A29/'src')))
