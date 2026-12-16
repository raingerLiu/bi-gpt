"""Whole-document split and independent direction labels. No candidate scoring."""
from common19 import *
from extract import Exclude,parse
from tempfile import TemporaryDirectory
FIRST=196608
END=458752
A08=HERE.parent/'a08-scale'
A09=HERE.parent/'a09-reliability'


def reserve():
    prev=load('fit')
    verify(prev['sources'])
    data=read(A14/'results/data.json')
    old=read(A09/'results/data.json')
    assert max(t['source_range'][1] for t in data['pools'].values())<FIRST
    assert min(t[r+'_range'][0] for t in old['seeds'].values() for r in ['base','cal'] if r+'_range' in t)>=END
    source=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb/train.bin'
    audit=read(AUDIT)['splits']['train.bin']
    assert digest(source)==audit['sha256']
    used={bytes.fromhex(x['sha256']) for x in audit['heldout_matches_zero_based_within_split']}
    def add(path,h):
        assert digest(path)==h
        used.update(sha256(d).digest() for d in dociter(path))
    add(OLD/'dev.eval',data['groups']['dev']['sha'])
    add(ROOT/'.runtime/a08/fresh.eval',read(A08/'results/data.json')['datasets']['fresh'])
    for s in SEEDS:
        add(OLD/f'{s}.64.all',data['pools'][str(s)]['levels']['64']['all'])
    # Include hashes from all later legacy pools and held-out source rows
    # through A17, including full versions of documents that were truncated.
    cutoff=read(A17/'results/data.json')['range'][1]
    for i,d in enumerate(dociter(source)):
        if i>cutoff:break
        if not FIRST<=i<END:used.add(sha256(d).digest())
    exclude=Exclude()
    stats=Counter()
    counts=[Counter(),Counter()]
    seen=[set(),set()]
    records=[]
    fragments=[]
    prompts=[]
    for i,d in enumerate(dociter(source)):
        if i==END:break
        if i<FIRST:continue
        key=sha256(d).digest()
        if key in used:
            stats['duplicates']+=1
            continue
        used.add(key)
        stats['documents']+=1
        stats['bytes']+=len(d)
        for r in (0,1):
            for k,v,a,b in parse(d,r,exclude,counts[r]):
                prefix=d[max(0,a+len(k)+2-128):a+len(k)+2] if r else b''
                if r:
                    assert prefix.endswith(k.encode()+b' (')
                    if v.lower().encode() in prefix.lower():
                        stats['in_prompt']+=1
                        continue
                if (k,v) in seen[r]:continue
                seen[r].add((k,v))
                part=d[max(0,a-32):b+32]
                fragments.append(part+SEP)
                prompts.append(prefix)
                records.append([k,v,r,i,a,b,key.hex(),len(part),sha256(prefix).hexdigest()])
    print(stats,counts,[len(t) for t in seen],flush=True)
    return stats,counts,records,fragments,prompts


def main():
    os.umask(0o077)
    start=cpu()
    src=hashes(HERE/'reserve.py',HERE/'extract.py',RES/'fit.json',AUDIT,*BANKS,
               A14/'results/data.json',A09/'results/data.json',A08/'results/data.json',
               A08/'tests/overlap.cpp',A17/'results/data.json')
    stats,counts,records,parts,prompts=reserve()
    p=TMP/'prefixes'
    p.write_bytes(b''.join(bytes([len(x)])+x for x in prompts))
    prep=cpu()-start
    build('overlap',A08/'tests/overlap.cpp')
    with TemporaryDirectory(dir=TMP) as tmp:
        f=Path(tmp)/'parts'
        f.write_bytes(b''.join(parts))
        stub=Path(tmp)/'stub'
        stub.write_bytes(b'x'*96)
        for s in SEEDS:
            rows=run(5,TMP/'overlap',OLD/f'{s}.64.all',stub,f).splitlines()
            for t,line in zip(records,rows,strict=True):
                n,_,_,flag=map(int,line.split())
                assert n==t[7]
                t.append(flag)
    verify(src)
    put('data',dict(sources=src,stats=stats,counts=counts,range=[FIRST,END],sha=store('evidence',records),
            n=len(records),prompts=digest(p),prep_ns=prep,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
