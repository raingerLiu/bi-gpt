from pathlib import Path
import sys
P29=Path(__file__).resolve().parent
A28=P29.parent/'a28-word-cue'
sys.path.insert(0,str(A28))
from train import *
from sample import natural
from qa import grades
from bench import diversity
from statistics import median
W29=ROOT/'.runtime/a29'
W29.mkdir(mode=0o700,exist_ok=True)
R29=P29/'results'
MODES=['base','plain','mix','gain','recent','wrong','boost']
TABLES=['cap','cap','cap','cap','recent','cap.wrong','cap']
def write29(k,v):(R29/f'{k}.json').write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def read29(k):return json.loads((R29/f'{k}.json').read_text())
def sources29(*p):return sources28(P29/'kit29.py',P29/'PLAN.md',A28/'train.py',A28/'src/link.hpp',R28/'train.json',SRC[6]/'utf8.hpp',*p)
def compile29(name):
    p=setup('many')
    build(W29/name,P29/'src'/f'{name}.cpp',('-I'+str(p),'-I'+str(A28/'src')))
def archive(name,data):
    f=R29/(name+'.gz')
    f.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    return digest(f)
def unpack(name,sha):
    f=R29/(name+'.gz')
    assert digest(f)==sha
    return json.loads(gzip.decompress(f.read_bytes()))
def check29(name):
    v=read29(name)
    verify(v['sources'])
    return v
