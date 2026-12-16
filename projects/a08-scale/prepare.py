"""Construct nested document streams and matched fragment pools. Never open test."""
from hashlib import file_digest, sha256
from pathlib import Path
from random import Random
import json, os, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
OUT=ROOT/'.runtime/a08'
DATA=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb'
A06=HERE.parent/'a06-byte-gates/results/pools.json'
AUDIT=HERE.parent/'a05-active-text/results/corpus.json'
SEP=bytes(8)
M=1<<20
SEEDS=tuple(range(810,816))


def digest(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def docs(path):
    tail=b''
    with path.open('rb') as f:
        while block:=f.read(M):
            parts=(tail+block).split(SEP)
            tail=parts.pop()
            yield from parts
    assert not tail


def write(path,data):
    path.write_bytes(data)
    return digest(path)


def stream(pool,n):
    out=bytearray()
    used=0
    for row in pool:
        part=row[:n]
        out.extend(part)
        out.extend(SEP)
        used+=1
        n-=len(part)
        if not n:
            return bytes(out),used
    raise ValueError('insufficient targets')


def main():
    os.umask(0o077)
    t=time.process_time_ns()
    OUT.mkdir(parents=True,exist_ok=True)
    prev=json.loads(A06.read_text())
    audit=json.loads(AUDIT.read_text())['splits']
    train=DATA/'train.bin'
    dev=DATA/'dev.bin'
    assert digest(train)==audit['train.bin']['sha256']
    assert digest(dev)==audit['dev.bin']['sha256']
    avoid={v['train_row']:v['sha256'] for v in audit['train.bin']['heldout_matches_zero_based_within_split']}
    fresh=(ROOT/'.runtime/a06/fresh.eval').read_bytes()
    assert sha256(fresh).hexdigest()==prev['datasets']['fresh']['sha256']
    blocked=list(docs(dev))+fresh.split(SEP)[:-1]
    seen={sha256(row).digest() for row in blocked}
    assert len(seen)==1116
    out=dict(script=digest(HERE/'prepare.py'),prev=digest(A06),audit=digest(AUDIT),
             datasets=dict(dev=write(OUT/'dev.eval',dev.read_bytes()),fresh=write(OUT/'fresh.eval',fresh)),seeds={})
    cutoff=max(v['last_doc'] for v in prev['seeds'].values())
    src=enumerate(docs(train))
    for i,row in src:
        key=sha256(row).digest()
        if i in avoid:
            assert key.hex()==avoid.pop(i)
        seen.add(key)
        if i==cutoff: break
    assert not avoid
    out['setup_ns']=time.process_time_ns()-t
    for s in SEEDS:
        begin=time.process_time_ns()
        pool=[]
        start=i+1
        while len(pool)<16384:
            i,row=next(src)
            assert i<audit['train.bin']['docs']-512 and len(row)>=96 and not b'\0' in row
            key=sha256(row).digest()
            if key in seen: continue
            seen.add(key)
            pool.append(row)
        rng=Random(s)
        rng.shuffle(pool)
        snippets=b''.join(r[j:j+96] for r in pool for j in [rng.randrange(len(r)-95)])
        full,large=stream(pool,8*M)
        _,small=stream(pool,M)
        out['seeds'][s]=dict(first=start,last=i,stream_docs=[small,large],
            stream=write(OUT/f'{s}.stream',full),short=write(OUT/f'{s}.short',snippets),
            ns=time.process_time_ns()-begin)
        print(s,start,i,small,large,flush=True)
    out['cpu_ns']=time.process_time_ns()-t
    (RES/'data.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
