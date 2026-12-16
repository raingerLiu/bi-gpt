"""Keep A09's training streams, reserve a new set of scoring documents."""
from hashlib import sha256, file_digest
from pathlib import Path
import json, os, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
OLD=HERE.parent/'a09-reliability'
TRAIN=ROOT/'.runtime/a09'
OUT=ROOT/'.runtime/a12'
AUDIT=HERE.parent/'a05-active-text/results/corpus.json'
SEP=bytes(8)
DEV=tuple(range(810,816))
HOLD=tuple(range(900,906))
SEEDS=DEV+HOLD


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def docs(path):
    tail=b''
    with path.open('rb') as f:
        while block:=f.read(1<<20):
            parts=(tail+block).split(SEP)
            tail=parts.pop()
            yield from parts
    assert not tail


def main():
    start=time.process_time_ns()
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    old=json.loads((OLD/'results/data.json').read_text())
    prior=json.loads((HERE.parent/'a08-scale/results/data.json').read_text())
    audit=json.loads(AUDIT.read_text())['splits']['train.bin']
    data=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb/train.bin'
    assert digest(data)==audit['sha256']
    out=dict(script=digest(HERE/'prepare.py'),audit=digest(AUDIT),old=digest(OLD/'results/data.json'),
             plan=digest(HERE/'PLAN.md'),pools={},groups={})
    for s in SEEDS:
        p=TRAIN/f'{s}.all'
        assert digest(p)==old['seeds'][str(s)]['all']
        assert p.stat().st_size==9*(1<<20)+8*(old['seeds'][str(s)]['base_docs']+old['seeds'][str(s)]['cal_docs'])
        out['pools'][s]=old['seeds'][str(s)]['all']
    seen=set()
    for p,h in [(TRAIN/'dev.eval',old['evals']['dev']),(ROOT/'.runtime/a08/fresh.eval',prior['datasets']['fresh'])]:
        assert digest(p)==h
        seen.update(sha256(r).digest() for r in docs(p))
    assert len(seen)==1116
    (OUT/'dev.eval').write_bytes((TRAIN/'dev.eval').read_bytes())
    last=json.loads((HERE.parent/'a11-document-memory/results/data.json').read_text())['range'][1]
    avoid={v['train_row']:v['sha256'] for v in audit['heldout_matches_zero_based_within_split']}
    reserved=[]
    for i,row in enumerate(docs(data)):
        key=sha256(row)
        if i in avoid: assert key.hexdigest()==avoid.pop(i)
        if i>last and key.digest() not in seen:
            assert i<audit['docs']-512 and row and not b'\0' in row
            reserved.append(row)
            if len(reserved)==1024: break
        seen.add(key.digest())
    assert len(reserved)==1024 and not avoid
    (OUT/'hold.eval').write_bytes(b''.join(r+SEP for r in reserved))
    out['range']=[last+1,i]
    for name in ('dev','hold'):
        p=OUT/f'{name}.eval'
        rows=list(docs(p))
        out['groups'][name]=dict(sha=digest(p),docs=len(rows),size=sum(map(len,rows)))
    out['cpu_ns']=time.process_time_ns()-start
    (RES/'data.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out['range'],out['groups'],out['cpu_ns'])


if __name__=='__main__':
    main()
