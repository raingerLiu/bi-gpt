"""Keep A09's training streams, reserve a new set of scoring documents."""
from hashlib import sha256, file_digest
from random import Random
from pathlib import Path
import json, os, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
OLD=HERE.parent/'a09-reliability'
TRAIN=ROOT/'.runtime/a09'
OUT=ROOT/'.runtime/a14'
AUDIT=HERE.parent/'a05-active-text/results/corpus.json'
SEP=bytes(8)
SEEDS=tuple(range(900,904))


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



M=1<<20
LEVELS={8:(512,1536),32:(512,1536,4096),64:(512,1536,4096,8192)}
A11=HERE.parent/'a11-document-memory'
A13=HERE.parent/'a13-span-readout'


def take(pool,limit):
    out=bytearray()
    used=0
    while limit:
        doc=pool.pop()
        piece=doc[:limit]
        out.extend(piece)
        out.extend(SEP)
        used+=1
        limit-=len(piece)
    return bytes(out),used


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.process_time_ns()
    old=json.loads((OLD/'results/data.json').read_text())
    prior=json.loads((HERE.parent/'a08-scale/results/data.json').read_text())
    audit=json.loads(AUDIT.read_text())['splits']['train.bin']
    source=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb/train.bin'
    assert digest(source)==audit['sha256']
    out=dict(script=digest(HERE/'prepare.py'),plan=digest(HERE/'PLAN.md'),audit=digest(AUDIT),
             old=digest(OLD/'results/data.json'),groups={},pools={})
    last=json.loads((A13/'results/data.json').read_text())['range'][1]
    used=set()
    for path,h in [(TRAIN/'dev.eval',old['evals']['dev']),
                   (ROOT/'.runtime/a08/fresh.eval',prior['datasets']['fresh'])]:
        assert digest(path)==h
        used.update(sha256(r).digest() for r in docs(path))
    assert len(used)==1116
    (OUT/'dev.eval').write_bytes((TRAIN/'dev.eval').read_bytes())
    exclude={v['train_row']:v['sha256'] for v in audit['heldout_matches_zero_based_within_split']}
    # Block any known duplicate with the test split, without loading it.
    used.update(bytes.fromhex(h) for h in exclude.values())
    ranges={}
    for s in SEEDS:
        for role in ('base','cal'):
            lo,hi=old['seeds'][str(s)][role+'_range']
            ranges[lo]=(hi,s,role)
    src=enumerate(docs(source))
    start_row=0
    for s in SEEDS:
        t=time.process_time_ns()
        pool=[]
        while len(pool)<32768:
            i,r=next(src)
            assert i<min(ranges) and r and not b'\0' in r
            key=sha256(r).digest()
            if key not in used:
                pool.append(r)
                used.add(key)
        Random(14000+s).shuffle(pool)
        info=dict(source_range=[start_row,i],levels={})
        start_row=i+1
        combined=(TRAIN/f'{s}.base').read_bytes()
        cal=(TRAIN/f'{s}.cal').read_bytes()
        assert sha256(combined+cal).hexdigest()==old['seeds'][str(s)]['all']
        info['cal']=sha256(cal).hexdigest()
        for mb in LEVELS:
            if mb==8: count=old['seeds'][str(s)]['base_docs']
            else:
                extra,count=take(pool,(mb-prev)*M)
                combined+=extra
            prev=mb
            assert len(combined.replace(SEP,b''))==mb*M
            info['levels'][mb]=level=dict(new_docs=count)
            for role,raw in [('base',combined),('all',combined+cal)]:
                path=OUT/f'{s}.{mb}.{role}'
                path.write_bytes(raw)
                level[role]=digest(path)
        info['cpu_ns']=time.process_time_ns()-t
        out['pools'][s]=info
        print(s,info['source_range'],[v['new_docs'] for v in info['levels'].values()],flush=True)
        del pool,combined
    # Replay every original A09 pool selection. Earlier rows were already
    # excluded in A09, so this also proves disjointness with the extensions.
    reserved=[]
    verified=[]
    hi=-1
    for i,r in src:
        key=sha256(r).digest()
        if i in exclude: assert key.hex()==exclude.pop(i)
        if i in ranges:
            hi,s,role=ranges[i]
            group=[]
        fresh=key not in used
        used.add(key)
        if i<=hi:
            if fresh:group.append(r)
            if i==hi:
                assert len(group)==(8192 if role=='base' else 2048)
                Random(s if role=='base' else s+9999).shuffle(group)
                group.reverse()
                data,count=take(group,M*(8 if role=='base' else 1))
                assert sha256(data).hexdigest()==old['seeds'][str(s)][role]
                assert count==old['seeds'][str(s)][role+'_docs']
                verified.append([s,role])
                hi=-1
                del group
        if i>last and fresh:
            assert i<audit['docs']-512
            reserved.append(r)
            if len(reserved)==1024:break
    assert not exclude and len(verified)==8 and len(reserved)==1024
    out['verified']=verified
    out['range']=[last+1,i]
    (OUT/'hold.eval').write_bytes(b''.join(r+SEP for r in reserved))
    for name in ('dev','hold'):
        p=OUT/f'{name}.eval'
        lengths=[len(x) for x in docs(p)]
        out['groups'][name]=dict(sha=digest(p),docs=len(lengths),size=sum(lengths))
    out['cpu_ns']=time.process_time_ns()-start
    (RES/'data.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out['range'],out['groups'],out['cpu_ns'])


if __name__=='__main__':
    main()
