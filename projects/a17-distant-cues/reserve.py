"""Reserve complete documents only after model freeze."""
from lib import *
from hashlib import sha256
from tempfile import TemporaryDirectory
sys.path.insert(0,str(A14))
from prepare import docs, SEP, AUDIT


def main():
    start=cpu()
    verify(get17('fit')['sources'])
    src=hashes([THIS/'reserve.py',LOG/'fit.json',THIS/'PLAN.md',RESULT/'data.json',AUDIT,A08/'tests/overlap.cpp',
                A14/'prepare.py',A14/'results/data.json',A14/'results/labels.json',
                A08/'results/data.json'])
    old=read(A14/'results/data.json')
    last=get('data')['range'][1]
    audit=read(AUDIT)['splits']['train.bin']
    train=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb/train.bin'
    assert digest(train)==audit['sha256']
    used={bytes.fromhex(x['sha256']) for x in audit['heldout_matches_zero_based_within_split']}
    for p,h in [(OLD/'dev.eval',old['groups']['dev']['sha']),
                (ROOT/'.runtime/a08/fresh.eval',read(A08/'results/data.json')['datasets']['fresh'])]:
        assert digest(p)==h
        used.update(sha256(d).digest() for d in docs(p))
    selected=[]
    for i,r in enumerate(docs(train)):
        key=sha256(r).digest()
        if i>last and key not in used:
            assert i<audit['docs']-512 and r and 0 not in r
            selected.append(r)
            if len(selected)==1024:break
        used.add(key)
    assert len(selected)==1024
    path=WORK/'hold.eval'
    path.write_bytes(b''.join(r+SEP for r in selected))
    meta=dict(size=sum(map(len,selected)),docs=len(selected),sha=digest(path))
    stages=[cpu()-start]
    build('overlap17',A08/'tests/overlap.cpp')
    overlaps={'dev':{str(t['seed']):t['overlap'] for t in read(A14/'results/labels.json')['trials']
                     if t['group']=='dev'},'hold':{}}
    for s in SEEDS:
        allfile=OLD/f'{s}.64.all'
        assert digest(allfile)==old['pools'][str(s)]['levels']['64']['all']
        with TemporaryDirectory(dir=OUT) as tmp:
            p=Path(tmp)/'stub'
            with allfile.open('rb') as f:p.write_bytes(f.read(96))
            rows=[list(map(int,r.split())) for r in run(5,'./overlap17',allfile,p,path).splitlines()]
        assert [r[0] for r in rows]==list(map(len,selected))
        overlaps['hold'][str(s)]=[j for j,r in enumerate(rows) if r[-1]]
    verify(src)
    print(last+1,i,meta,[len(v) for v in overlaps['hold'].values()])
    put17('data',dict(sources=src,hold=meta,range=[last+1,i],overlap=overlaps,
                     prep_ns=stages[0],cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
