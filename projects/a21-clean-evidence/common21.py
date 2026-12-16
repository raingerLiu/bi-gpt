from pathlib import Path
from hashlib import sha256,file_digest
import os,sys,time,resource,subprocess,gzip,json
from collections import Counter,defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
WORK=ROOT/'.runtime/a21'
RAW=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb'
AUDIT=HERE.parent/'a05-active-text/results/corpus.json'
BANK=ROOT/'shared/datasets'
QA=[BANK/f'{k}-qa.jsonl' for k in ('base','gen')]
SEP=bytes(8)
LEVELS=[65,256,512,1024]
M=1<<20


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return list(map(json.loads,p.read_text().splitlines()))


def get(name):
    return read(RES/f'{name}.json')


def save(name,v):
    (RES/f'{name}.json').write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def hashes(*paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in (HERE/'PLAN.md',HERE/'common21.py',*paths)}


def verify(src):
    for k,v in src.items():assert digest(ROOT/k)==v,k


def cpu():
    t=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((t.ru_utime+t.ru_stime)*1e9)


def run(core,*args):
    return subprocess.check_output(['taskset','-c',str(core),*map(str,args)],cwd=WORK,text=True)


def build(name):
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror',
                    HERE/f'src/{name}.cpp','-o',WORK/name],check=True)


def docs(p):
    tail=b''
    with p.open('rb') as f:
        while block:=f.read(M):
            parts=(tail+block).split(SEP)
            tail=parts.pop()
            yield from parts
    assert not tail
