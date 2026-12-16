"""Reserve untouched documents and build the 8+1 MiB streams."""
import json, os, sys, time
from pathlib import Path
from hashlib import sha256
from random import Random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'.runtime/a09'
RES=HERE/'results'
OLD=HERE.parent/'a08-scale'
OLDOUT=ROOT/'.runtime/a08'
sys.path.append(str(OLD))
# Avoid a module-name collision with A08's prepare.py.
from importlib.util import module_from_spec, spec_from_file_location
spec=spec_from_file_location('a08_data',OLD/'prepare.py')
prev=module_from_spec(spec)
spec.loader.exec_module(prev)
digest,docs,write=prev.digest,prev.docs,prev.write
SEP,M=prev.SEP,prev.M
DEV=prev.SEEDS
NEW=tuple(range(900,906))
SEEDS=DEV+NEW


def main():
    os.umask(0o077)
    start=time.process_time_ns()
    OUT.mkdir(parents=True,exist_ok=True)
    data=json.loads((OLD/'results/data.json').read_text())
    assert data['script']==digest(OLD/'prepare.py') and data['audit']==digest(prev.AUDIT)
    audit=json.loads(prev.AUDIT.read_text())['splits']['train.bin']
    path=prev.DATA/'train.bin'
    assert digest(path)==audit['sha256']
    out=dict(script=digest(HERE/'prepare.py'),a08=digest(OLD/'results/data.json'),seeds={},evals={})
    seen=set()
    for name in ('dev','fresh'):
        raw=OLDOUT/f'{name}.eval'
        assert digest(raw)==data['datasets'][name]
        seen.update(sha256(row).digest() for row in docs(raw))
    out['evals']['dev']=write(OUT/'dev.eval',(OLDOUT/'dev.eval').read_bytes())
    last=max(v['last'] for v in data['seeds'].values())
    src=enumerate(docs(path))
    avoid={v['train_row']:v['sha256'] for v in audit['heldout_matches_zero_based_within_split']}
    for i,row in src:
        h=sha256(row)
        if i in avoid: assert h.hexdigest()==avoid.pop(i)
        seen.add(h.digest())
        if i==last: break
    assert not avoid
    out['setup_ns']=time.process_time_ns()-start

    def take(n):
        nonlocal last
        rows=[]
        first=last+1
        while len(rows)<n:
            last,r=next(src)
            assert last<audit['docs']-512 and r and not b'\0' in r
            key=sha256(r).digest()
            if key in seen: continue
            seen.add(key)
            rows.append(r)
        return rows,[first,last]

    for s in SEEDS:
        t=time.process_time_ns()
        info={}
        if s in DEV:
            raw=OLDOUT/f'{s}.stream'
            assert digest(raw)==data['seeds'][str(s)]['stream']
            base=raw.read_bytes()
            info['base_docs']=data['seeds'][str(s)]['stream_docs'][1]
        else:
            pool,info['base_range']=take(8192)
            Random(s).shuffle(pool)
            base,info['base_docs']=prev.stream(pool,8*M)
        pool,info['cal_range']=take(2048)
        Random(s+9999).shuffle(pool)
        cal,info['cal_docs']=prev.stream(pool,M)
        info['base']=write(OUT/f'{s}.base',base)
        info['cal']=write(OUT/f'{s}.cal',cal)
        info['all']=write(OUT/f'{s}.all',base+cal)
        assert len(base)==8*M+8*info['base_docs'] and len(cal)==M+8*info['cal_docs']
        info['ns']=time.process_time_ns()-t
        out['seeds'][s]=info
    reserve,out['hold_range']=take(768)
    out['evals']['hold']=write(OUT/'hold.eval',b''.join(r+SEP for r in reserve))
    out['hold_bytes']=sum(map(len,reserve))
    out['cpu_ns']=time.process_time_ns()-start
    print(out['hold_range'],out['hold_bytes'],out['cpu_ns'],flush=True)
    (RES/'data.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
