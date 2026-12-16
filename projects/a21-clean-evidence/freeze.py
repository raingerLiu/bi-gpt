"""Build a reusable stream. Never look at an answer or rank a document by content."""
from common21 import *


def main():
    os.umask(0o077)
    WORK.mkdir(mode=0o700,parents=True,exist_ok=True)
    RES.mkdir(exist_ok=True)
    start=cpu()
    info={i:next(HERE.parent.glob(f'a{i:02}-*/results/data.json')) for i in [*range(8,18),19,20]}
    src=hashes(HERE/'freeze.py',HERE/'src/filter.cpp',AUDIT,*info.values(),*QA)
    prior={i:read(path) for i,path in info.items()}
    lo=prior[19]['range'][0]
    assert prior[19]['range'][1]==prior[20]['range'][0]
    hi=prior[20]['range'][1]
    last=prior[9]['hold_range'][1]
    for i in range(10,18):
        assert prior[i]['range'][0]==last+1
        last=prior[i]['range'][1]
    tail=prior[9]['hold_range'][0]
    assert (lo,hi,tail,last)==(196608,720896,991374,1000336)
    meta=read(AUDIT)['splits']
    source=RAW/'train.bin'
    assert digest(source)==meta['train.bin']['sha256']
    pool=WORK/'pool.bin'
    blocked={bytes.fromhex(t['sha256']) for t in meta['train.bin']['heldout_matches_zero_based_within_split']}
    for p,h in [(RAW/'dev.bin',meta['dev.bin']['sha256']),(ROOT/'.runtime/a08/fresh.eval',prior[8]['datasets']['fresh'])]:
        assert digest(p)==h
        blocked.update(sha256(d).digest() for d in docs(p))
    for i,d in enumerate(docs(source)):
        if lo<=i<hi or i>=tail:blocked.add(sha256(d).digest())
    counts=Counter()
    indices=[]
    with pool.open('wb') as f:
        for i,d in enumerate(docs(source)):
            if lo<=i<hi or i>=tail:
                counts['reserved']+=1
                continue
            h=sha256(d).digest()
            if h in blocked:
                counts['other_exclusions_or_duplicate']+=1
                continue
            blocked.add(h)
            indices.append(i)
            f.write(d+SEP)
            counts['eligible_bytes']+=len(d)
    assert i+1==meta['train.bin']['docs']
    del blocked
    setup=cpu()-start
    questions=[r['q'].encode('ascii') for p in QA for r in rows(p)]
    assert len(questions)==108 and min(map(len,questions))>0
    prompt=WORK/'questions.txt'
    prompt.write_bytes(b''.join(x+b'\n' for x in questions))
    build('filter')
    flags=WORK/'flags'
    tally=list(map(int,run(5,'./filter',prompt,pool,flags).split()))
    mark=flags.read_bytes()
    assert len(mark)==tally[0]==len(indices)
    assert not any(k&1 and not k&2 for k in mark)
    screened=cpu()-start-setup
    raw=WORK/'clean.bin'
    merged=sha256()
    kept=[]
    levels={}
    def freeze(name):
        levels[name]=dict(docs=len(kept),bytes=counts['bytes'],sha=merged.hexdigest(),
                          size=counts['bytes']+8*len(kept))
    with raw.open('wb') as f:
        for idx,tag,d in zip(indices,mark,docs(pool),strict=True):
            if tag:
                k='exact' if tag&1 else 'fold_extra' if tag&2 else 'short_extra'
                counts[k]+=1
                counts[k+'_bytes']+=len(d)
                continue
            for m in LEVELS:
                if str(m) not in levels and counts['bytes']+len(d)>m*M:freeze(str(m))
            assert d and 0 not in d
            kept.append(idx)
            counts['bytes']+=len(d)
            f.write(d+SEP)
            merged.update(d+SEP)
    freeze('all')
    assert digest(raw)==levels['all']['sha']
    import struct
    data=struct.pack('<%dI'%len(kept),*kept)
    p=RES/'rows.gz'
    p.write_bytes(gzip.compress(data,mtime=0))
    verify(src)
    out=dict(sources=src,levels=levels,counts=counts,source_rows=i+1,
             n=len(indices),row_sha=digest(p),flags=digest(flags),questions=digest(prompt),
             short=sum(len(x)<16 for x in questions),setup_ns=setup,filter_ns=screened,cpu_ns=cpu()-start)
    save('freeze',out)
    print(counts,levels,out['cpu_ns'],flush=True)


if __name__=='__main__':
    main()
