from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
A=HERE.parent/'a25-causal-memory'
sys.path.insert(0,str(A))
from gates import *
from stats import stats,manifest
import numpy as np
import mmap
OUT=ROOT/'.runtime/a26'
RES=HERE/'results'
OUT.mkdir(mode=0o700,exist_ok=True)
RES.mkdir(exist_ok=True)
def get(name):return json.loads((RES/(name+'.json')).read_text())
def put(name,v):(RES/(name+'.json')).write_text(json.dumps(v,indent=1)+'\n')
def filemap(*names):return {k:digest(OUT/k) for k in names}
def pin(name,*files):
    d=get(name)
    verify(d['sources'])
    for f in files:assert digest(OUT/f)==d['files'][f],f
    return d
def build(name,path,extra=()):
    inc=[OUT,HERE/'src',D,A/'src',*(SRC[j] for j in (6,11,15,16,17,18))]
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',*extra,
                    *['-I'+str(p) for p in inc],path,'-o',OUT/name],check=True)
def invoke(core,name,*args):
    return subprocess.check_output(['taskset','-c',str(core),OUT/name,*map(str,args)],text=True,cwd=OUT)
def common():
    return [HERE/'lab.py',HERE/'PLAN.md',A/'stats.py',A/'gates.py',A/'common25.py',*headers(),
            HERE/'src/separate.hpp',HERE/'src/calibrate.cpp',R/'data.json']
def split():
    parts=manifest()
    used=set()
    seen=set()
    assert digest(DATA)==TRAIN_SHA
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as stream:
        for rows in parts.values():
            for s,d,x,n in rows:
                used.add(s)
                seen.add(hashlib.sha256(stream[x:x+n]).digest())
        grouped=defaultdict(list)
        cursor=0
        for d,(s,a,b) in enumerate(struct.iter_unpack('<III',gzip.decompress(MAP.read_bytes()))):
            if s not in used:grouped[s].append((s,d,cursor,b-a))
            cursor+=b-a+8
        sources=sorted(grouped,key=lambda s:hashlib.sha256(f'a25.{s}'.encode()).digest())[:1536]
        entries=[v for s in sources for v in grouped[s]]
        with (OUT/'extra').open('wb') as out:
            for s,d,x,n in entries:
                buf=stream[x:x+n]
                h=hashlib.sha256(buf).digest()
                assert h not in seen and s not in used and stream[x+n:x+n+8]==SEP
                seen.add(h)
                out.write(buf+SEP)
    return entries

def main():
    t=cpu()
    src=bind(*common(),R/'diagnose.json',R/'small_tree.json',MAP)
    check('data','cal')
    check('small_tree','tree.512')
    adapted()
    entries=split()
    out=RES/'extra.gz'
    out.write_bytes(gzip.compress(json.dumps(entries,separators=(',',':')).encode(),mtime=0))
    build('calibrate',HERE/'src/calibrate.cpp')
    logs={}
    for m in ['one','many']:
        logs[m]=list(map(int,invoke(9,'calibrate',D/'tree.512',D/'cal',m,m+'.gate').split()))
        assert logs[m][4]<6*1024**2
    assert (OUT/'one.gate').read_bytes()[:15360]==(OUT/'many.gate').read_bytes()[:15360]
    assert sum(logs['one'][:3])==load('gates')['logs']['single'][5]
    assert sum(logs['many'][:3])==load('gates')['logs']['multi'][5]
    verify(src)
    put('setup',dict(sources=src,logs=logs,sha=digest(out),files=filemap('extra','one.gate','many.gate'),cpu_ns=cpu()-t))
    print(logs,len(entries))
if __name__=='__main__':main()
