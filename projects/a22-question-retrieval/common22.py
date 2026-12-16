from pathlib import Path
from hashlib import sha256,file_digest
import json,sys,os,subprocess,resource,time,struct,gzip
from collections import Counter,defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=ROOT/'.runtime/a22'
RES=HERE/'results'
DATA=ROOT/'.runtime/a21/final.bin'
TRAIN_SHA='3867ba4a7ada5c911c65365aa138ae7a2d7d10f6b466d74c9df8de683ea8058e'
DEV=ROOT/'data/processed/fineweb/dev.bin'
DEV_SHA='0a1fa2b40938885c906aaf3501ecaf5659ae98b0fc94fccc4943ee1b69bcb1c0'
SEP=bytes(8)
M=1<<20
BANK=ROOT/'shared/datasets'
QA=[BANK/f'{k}-qa.jsonl' for k in ('base','gen')]


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return list(map(json.loads,p.read_text().splitlines()))


def load(k):
    return read(RES/f'{k}.json')


def save(k,v):
    (RES/f'{k}.json').write_text(json.dumps(v,ensure_ascii=False,indent=1)+'\n')


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def hashes(*files):
    return {str(f.relative_to(ROOT)):digest(f) for f in [HERE/'common22.py',*files]}


def verify(src):
    for k,h in src.items():assert digest(ROOT/k)==h,k


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def build(name,src=None):
    WORK.mkdir(exist_ok=True,mode=0o700,parents=True)
    RES.mkdir(exist_ok=True)
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
        src or HERE/f'src/{name}.cpp','-o',WORK/name],check=True)


def run(core,*args):
    return subprocess.check_output(['taskset','-c',str(core),*map(str,args)],cwd=WORK,text=True)
