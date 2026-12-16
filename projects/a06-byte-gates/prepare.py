"""Rebuild paired A05 targets without overwriting A05. Reserve separate documents."""
from pathlib import Path
from hashlib import sha256
from random import Random
import json, os, struct, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get('LOOP_DATA', ROOT/'data'))/'processed/fineweb'
OUT = ROOT/'.runtime/a06'
PREV = HERE.parent/'a05-active-text/results'
SEP = bytes(8)
SPLITS = {'even':range(600,616),'odd':range(700,708),'fresh':range(800,808)}


def docs(f):
    tail = b''
    with f.open('rb') as src:
        while chunk := src.read(1<<20):
            parts = (tail+chunk).split(SEP)
            tail=parts.pop()
            yield from parts
    assert not tail


def digest(data):
    return sha256(data).hexdigest()


def main():
    OUT.mkdir(exist_ok=True,parents=True,mode=0o700)
    start=time.process_time_ns()
    meta=json.loads((DATA/'split.json').read_text())
    prev=json.loads((PREV/'pools.json').read_text())
    archived={t['seed']:t['runs']['bytes-random']['indices_sha'] for p in ('initial','confirm')
              for t in json.loads((PREV/(p+'.json')).read_text())['trials']}
    for name in ('train.bin','dev.bin','test.bin'):
        with (DATA/name).open('rb') as f:
            assert __import__('hashlib').file_digest(f,'sha256').hexdigest()==meta[name]['sha256']
    reserved={sha256(row).digest() for f in ('dev.bin','test.bin') for row in docs(DATA/f)}
    evals={s:[] for s in SPLITS}
    for row in docs(DATA/'dev.bin'):
        evals['odd' if sha256(row).digest()[0]&1 else 'even'].append(row)
    seen=set()
    start_eval=meta['train.bin']['docs']-512
    src=enumerate(docs(DATA/'train.bin'))
    setup_ns=time.process_time_ns()-start
    result={'setup_ns':setup_ns, 'datasets':{},'seeds':{},'source':digest(Path(__file__).read_bytes())}
    for group,seeds in SPLITS.items():
        for seed in seeds:
            t=time.process_time_ns()
            rng=Random(seed)
            pool=[]
            while len(pool)<(32768 if seed<800 else 4096):
                pos,row=next(src)
                assert pos<start_eval
                key=sha256(row).digest()
                if key in seen or key in reserved:
                    continue
                seen.add(key)
                offset=rng.randrange(len(row)-95)
                pool.append(row[offset:offset+96])
            rng.shuffle(pool)
            if seed<800:
                assert digest(b''.join(pool))==prev['pools'][str(seed)]['sha256']
                ids=[*range(512), *range(512,512+3584*4,4)]
                assert digest(struct.pack('<4096I',*ids))==archived[seed]
                pool=[pool[i] for i in ids]
            data=b''.join(pool)
            (OUT/f'{seed}.train').write_bytes(data)
            result['seeds'][seed]=dict(sha256=digest(data),group=group,last_doc=pos,
                                      prepare_ns=time.process_time_ns()-t)
    t=time.process_time_ns()
    for pos,row in src:
        key=sha256(row).digest()
        if pos>=start_eval and key not in seen and key not in reserved:
            evals['fresh'].append(row)
        seen.add(key)
    assert pos+1==meta['train.bin']['docs']
    for group,rows in evals.items():
        data=b''.join(row+SEP for row in rows)
        if group!='fresh':
            assert digest(data)==prev['dev'][group]['sha256']
        (OUT/(group+'.eval')).write_bytes(data)
        result['datasets'][group]=dict(sha256=digest(data),docs=len(rows),size=sum(map(len,rows)))
    result['reserve_ns']=time.process_time_ns()-t
    print(result['datasets'],flush=True)
    t=time.process_time_ns()
    for group,seeds in SPLITS.items():
        suffixes={}
        overlaps={s:set() for s in seeds}
        for s in seeds:
            data=(OUT/f'{s}.train').read_bytes()
            for j in range(32,len(data),96):
                suffixes.setdefault(data[j:j+64],set()).add(s)
        for i,row in enumerate(evals[group]):
            for j in range(len(row)-63):
                for s in suffixes.get(row[j:j+64],()):
                    overlaps[s].add(i)
        for s in seeds:
            result['seeds'][s]['overlap_docs']=sorted(overlaps[s])
    result['overlap_ns']=time.process_time_ns()-t
    (HERE/'results/pools.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
