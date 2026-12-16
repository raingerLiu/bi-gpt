"""Remove new exact duplicates created by clipping, then seal the byte stream."""
from common21 import *
from measure import measure
import struct


def main():
    start=cpu()
    os.umask(0o077)
    frozen=get('lines')
    for name in ('freeze','lines','coverage','ledger'):verify(get(name)['sources'])
    src=hashes(HERE/'finalize.py',HERE/'src/filter.cpp',HERE/'src/count.cpp',HERE/'tests/verify.cpp',
               RES/'lines.json',RES/'ledger.json',RES/'coverage.json',RES/'freeze.json',
               BANK/'diag/diag-qa.jsonl',*QA)
    build('filter')
    build('count')
    subprocess.run(['g++','-std=c++17','-O3',HERE/'tests/verify.cpp','-o',WORK/'verify'],check=True)
    p=WORK/'line_folded.bin'
    assert digest(p)==frozen['modes']['line_folded']['sha']
    ledger=WORK/'source.map'
    assert digest(ledger)==get('ledger')['sha']
    target=WORK/'final.bin'
    kept=[]
    drop=[]
    marked=set()
    levels={}
    total=0
    h=sha256()
    def stamp(name):
        levels[name]=dict(docs=len(kept),bytes=total,size=total+len(kept)*8,sha=h.hexdigest())
    with target.open('wb') as out:
        for i,((r,a,b),d) in enumerate(zip(struct.iter_unpack('<III',ledger.read_bytes()),docs(p),strict=True)):
            z=sha256(d).digest()
            assert len(d)==b-a and z
            if z in marked:
                drop.append(i)
                continue
            marked.add(z)
            for m in LEVELS:
                if str(m) not in levels and total+len(d)>m*M:stamp(str(m))
            kept.append((r,a,b))
            out.write(d+SEP)
            h.update(d+SEP)
            total+=len(d)
    stamp('all')
    assert digest(target)==levels['all']['sha']
    outmap=RES/'final-map.gz'
    outmap.write_bytes(gzip.compress(b''.join(struct.pack('<III',*v) for v in kept),compresslevel=4,mtime=0))
    prep_ns=cpu()-start
    assert digest(WORK/'questions.txt')==get('freeze')['questions']
    markers=subprocess.check_output(['taskset','-c','5',WORK/'verify',target],input=(WORK/'questions.txt').read_bytes())
    assert len(markers)==len(kept) and not any(markers)
    patterns=(WORK/'patterns').read_text().splitlines()
    assert patterns==list(get('coverage')['levels']['all']['counts'])
    result=measure(target,levels,patterns)
    diag=rows(BANK/'diag/diag-qa.jsonl')
    extra={}
    for group in ('reverse','comp','other'):
        questions=[q['q'].encode() for q in diag if
            (q['split'] if q['split'] in ['reverse','comp'] else 'other')==group]
        inp=WORK/'check-extra'
        inp.write_bytes(b''.join(x+b'\n' for x in questions))
        run(5,'./filter',inp,target,WORK/'diag-flags')
        flags=(WORK/'diag-flags').read_bytes()
        assert len(flags)==len(kept)
        extra[group]=dict(n=len(questions),exact=sum(bool(f&1) for f in flags),folded=sum(bool(f&2) for f in flags))
    print('duplicate removals',len(drop),'final',levels['all'],'extra',extra,flush=True)
    samples=get('ledger')['samples']
    check=[]
    for i,t in enumerate(result['all']['groups'],1):
        for j,(length,idx,off) in enumerate(t['examples'],1):
            row,a,b=kept[idx]
            ref=next((s for s in samples if (s['row'],s['pos'],s['size'])==(row,a+off,length)),None)
            check.append([f'{i:02}.{j}',ref['id'] if ref else None,row,a+off,length])
    print([v for v in check if v[0]!=v[1]])
    verify(src)
    save('final',dict(sources=src,levels=levels,excluded=drop,overlap=sum(markers),extra=extra,results=result,
               map=digest(outmap),source_docs=len({k for k,a,b in kept}),samples=check,
               prep_ns=prep_ns,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
