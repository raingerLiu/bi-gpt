"""Build an address map for the strict line stream and sample the same evidence protocol."""
from common21 import *
import struct


def main():
    start=cpu()
    src=hashes(HERE/'ledger.py',RES/'lines.json',RES/'freeze.json',RES/'samples.json',
               HERE/'COVERAGE.md',HERE/'LINES.md')
    d=get('lines')['modes']['line_folded']
    frozen=get('freeze')
    orig=RES/'rows.gz'
    assert digest(orig)==frozen['row_sha']
    intact=iter(struct.iter_unpack('<I',gzip.decompress(orig.read_bytes())))
    cut=RES/'line_folded.gz'
    assert digest(cut)==d['cuts']
    cuts=defaultdict(list)
    for j,a,b in struct.iter_unpack('<III',gzip.decompress(cut.read_bytes())):cuts[j].append((a,b))
    mapping=[]
    # Recover row numbers for the eligible sequence by replaying SHA-256 exclusions.
    prior=read(HERE.parent/'a08-scale/results/data.json')
    used={bytes.fromhex(t['sha256']) for t in read(AUDIT)['splits']['train.bin']['heldout_matches_zero_based_within_split']}
    for p,h in [(RAW/'dev.bin',prior['datasets']['dev']),(ROOT/'.runtime/a08/fresh.eval',prior['datasets']['fresh'])]:
        assert digest(p)==h
        used.update(sha256(x).digest() for x in docs(p))
    file=RAW/'train.bin'
    assert digest(file)==read(AUDIT)['splits']['train.bin']['sha256']
    for i,x in enumerate(docs(file)):
        if 196608<=i<720896 or i>=991374:used.add(sha256(x).digest())
    j=0
    tags=(WORK/'flags').read_bytes()
    assert sha256(tags).hexdigest()==frozen['flags']
    for i,x in enumerate(docs(file)):
        h=sha256(x).digest()
        if h in used:continue
        used.add(h)
        if tags[j]:
            for a,b in cuts.pop(j,[]):mapping.append((i,a,b))
        else:
            assert next(intact)[0]==i
            mapping.append((i,0,len(x)))
        j+=1
    assert not cuts and j==len(tags) and not list(intact) and len(mapping)==d['stats']['docs']
    file=WORK/'line_folded.bin'
    assert digest(file)==d['sha']
    raw=WORK/'source.map'
    raw.write_bytes(b''.join(struct.pack('<III',*v) for v in mapping))
    selected=defaultdict(list)
    for k,t in enumerate(d['result']['groups'],1):
        for rank,(length,number,a) in enumerate(t['examples'],1):
            selected[number].append((f'{k:02}.{rank}',length,a))
    samples=[]
    excerpts={}
    independent=set()
    for i,x in enumerate(docs(file)):
        if i not in selected:continue
        original,first,last=mapping[i]
        assert len(x)==last-first
        for label,n,pos in selected[i]:
            independent.add(original)
            samples.append(dict(id=label,doc=i,row=original,pos=pos+first,size=n,sha=sha256(x).hexdigest()))
            excerpts[label]=[x[max(0,pos-90):pos].decode(errors='replace'),x[pos:pos+n].decode(),
                              x[pos+n:pos+n+90].decode(errors='replace')]
    (WORK/'line-text.json').write_text(json.dumps(excerpts))
    check=get('samples')['selected']
    by_span={(r['row'],r['pos'],r['size']):r['id'] for r in check}
    for v in samples:v['reuse']=by_span.get((v['row'],v['pos'],v['size']))
    print('samples',len(samples),len(independent),'new',sum(not r['reuse'] for r in samples))
    verify(src)
    save('ledger',dict(sources=src,sha=digest(raw),independent=len(independent),
                       samples=sorted(samples,key=lambda v:v['id']),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
