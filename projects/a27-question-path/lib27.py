from pathlib import Path
import sys
P27=Path(__file__).resolve().parent
A26=P27.parent/'a26-separated-memory'
sys.path.insert(0,str(A26))
from binding import *
from bench import model_args
W=ROOT/'.runtime/a27'
W.mkdir(mode=0o700,exist_ok=True)
R27=P27/'results'
def save27(k,v):(R27/f'{k}.json').write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def load27(k):return json.loads((R27/f'{k}.json').read_text())
def zipped(k,v):
    f=R27/(k+'.gz')
    f.write_bytes(gzip.compress(json.dumps(v,separators=(',',':')).encode(),mtime=0))
    return digest(f)
def unzip(k,sha):
    p=R27/(k+'.gz')
    assert digest(p)==sha
    return json.loads(gzip.decompress(p.read_bytes()))
def sources(*p):return bind(P27/'lib27.py',P27/'PLAN.md',*p)
def check27(k):
    r=load27(k)
    verify(r['sources'])
    return r
def write_pairs(path,pairs):
    with path.open('wb') as f:
        for pair in pairs:
            for x in pair:
                assert 0<len(x)<256 and bytes(1) not in x
                f.write(bytes([len(x)])+x)
def compile27(name):
    p=setup('many')
    build(W/name,P27/'src'/f'{name}.cpp',('-I'+str(p),))
def old():
    q={v['id']:v for group in bank().values() for v in group}
    for g,xx,xy,yx,yy in get('binding')['pairs']:
        a,b=xy.split('/')
        assert [xx,yx,yy]==[a+'/'+a,b+'/'+a,b+'/'+b]
        yield [g,a,b],[prompt(q[a]),prompt(q[b]),q[a]['answers'][0].encode(),q[b]['answers'][0].encode()]
