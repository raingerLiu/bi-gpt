"""Shared paths, provenance and accounting for the definition experiment."""
from pathlib import Path
from hashlib import sha256,file_digest
from collections import Counter,defaultdict
import json,os,sys,resource,subprocess,time,gzip,struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
A14=HERE.parent/'a14-memory-scale'
A18=HERE.parent/'a18-packed-cues'
A17=HERE.parent/'a17-distant-cues'
AUDIT=HERE.parent/'a05-active-text/results/corpus.json'
RES=HERE/'results'
TMP=ROOT/'.runtime/a19'
OLD=ROOT/'.runtime/a14'
SEEDS=tuple(range(900,904))
SEP=bytes(8)
BANKS=[ROOT/'shared/datasets'/k for k in ('base-qa.jsonl','gen-qa.jsonl','diag/diag-qa.jsonl')]


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def load(k):
    return read(RES/f'{k}.json')


def put(k,v):
    (RES/f'{k}.json').write_text(json.dumps(v,indent=1)+'\n')


def hashes(*paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in (HERE/'PLAN.md',HERE/'common19.py',*paths)}


def verify(src):
    for p,h in src.items():assert digest(ROOT/p)==h,p


def cpu():
    v=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((v.ru_utime+v.ru_stime)*1e9)


def run(core,*argv):
    return subprocess.check_output(['taskset','-c',str(core),*map(str,argv)],cwd=TMP,text=True)


def build(name,source=None):
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    *[str(x) for d in (OLD,HERE.parent/'a06-byte-gates/src',HERE.parent/'a11-document-memory/src',
                      HERE.parent/'a15-long-context/src',HERE.parent/'a16-repeat/src',A17/'src',A18/'src')
                      for x in ('-I',d)],source or HERE/f'src/{name}.cpp','-o',TMP/name],check=True)


def store(k,v):
    p=RES/f'{k}.gz'
    p.write_bytes(gzip.compress(json.dumps(v,separators=(',',':')).encode(),mtime=0))
    return digest(p)


def unstore(k,h):
    p=RES/f'{k}.gz'
    assert digest(p)==h
    return json.loads(gzip.decompress(p.read_bytes()))


def dociter(p):
    tail=b''
    with p.open('rb') as f:
        while block:=f.read(1<<20):
            values=(tail+block).split(SEP)
            tail=values.pop()
            yield from values
    assert not tail
