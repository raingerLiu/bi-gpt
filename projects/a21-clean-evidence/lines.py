from common21 import *
from measure import measure
import struct


def emit(f,d,marks,mode):
    # marks correspond only to nonempty lines. Newline boundaries carry no label.
    pieces=[]
    pos=0
    lo=0
    for line in d.split(b'\n'):
        end=pos+len(line)
        if line and next(marks)&mode:
            if lo<pos and d[lo:pos].strip():pieces.append((lo,pos))
            lo=end+1
        pos=end+1
    if lo<len(d) and d[lo:].strip():pieces.append((lo,len(d)))
    for x,y in pieces:f.write(d[x:y]+SEP)
    return pieces


def split(mode,name,flags,raw_marks):
    marks=iter(raw_marks)
    p=WORK/(name+'.bin')
    cuts=bytearray()
    stats=Counter()
    with p.open('wb') as f:
        for idx,(v,d) in enumerate(zip(flags,docs(WORK/'pool.bin'),strict=True)):
            if not v:
                f.write(d+SEP)
                stats['bytes']+=len(d)
                stats['docs']+=1
                continue
            pieces=emit(f,d,marks,mode)
            if pieces:stats['retained']+=1
            if (v&mode) and pieces:stats['rescued']+=1
            for x,y in pieces:
                stats['docs']+=1
                stats['bytes']+=y-x
                cuts.extend(struct.pack('<III',idx,x,y))
    assert not list(marks)
    return p,stats,cuts


def main():
    start=cpu()
    info=get('freeze')
    verify(info['sources'])
    src=hashes(HERE/'lines.py',HERE/'LINES.md',RES/'freeze.json',RES/'coverage.json',RES/'contrast.json',
               HERE/'measure.py',HERE/'src/count.cpp',HERE/'tests/verify.cpp')
    verify(get('coverage')['sources'])
    flags=(WORK/'flags').read_bytes()
    assert sha256(flags).hexdigest()==info['flags']
    tmp=WORK/'tagged-lines'
    with tmp.open('wb') as f:
        for d,t in zip(docs(WORK/'pool.bin'),flags,strict=True):
            if t:
                for a in d.split(b'\n'):
                    if a:f.write(a+SEP)
    run(5,'./filter',WORK/'questions.txt',tmp,WORK/'line-flags')
    marks=(WORK/'line-flags').read_bytes()
    keys=(WORK/'patterns').read_text().splitlines()
    subprocess.run(['g++','-std=c++17','-O3',HERE/'tests/verify.cpp','-o',WORK/'verify'],check=True)
    modes={}
    for mode,name in [(7,'line_folded'),(1,'line_exact')]:
        p,stats,cuts=split(mode,name,flags,marks)
        c=RES/(name+'.gz')
        c.write_bytes(gzip.compress(cuts,mtime=0))
        with (WORK/'questions.txt').open('rb') as f:
            data=subprocess.check_output(['taskset','-c','5',WORK/'verify',p],stdin=f)
        assert len(data)==stats['docs'] and all(not (v&mode) for v in data)
        counts=measure(p,{name:stats},keys)[name]
        modes[name]=dict(stats=stats,cuts=digest(c),sha=digest(p),other_hits=sum(bool(x) for x in data),result=counts)
        print(name,stats,counts['counts']['berlin wall'],flush=True)
    verify(src)
    save('lines',dict(sources=src,modes=modes,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
