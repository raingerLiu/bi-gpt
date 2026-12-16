from common import *
pat=re.compile(rb'(?:^|[.?!\n])[ \t]*((?:who|what|when|where|how|which|why) [^?!\n.]{10,140}\?)[ \n\t]+([^?!\n.]{10,220})[.\n]',re.I)
def key(source):return sha256(f'a24.{source}'.encode()).digest()
def features(s):
    w=words(s)
    return {tuple(w)}|{tuple(w[j:j+5]) for j in range(len(w)-4)}
def main():
    start=cpu()
    assert digest(DATA)==TRAIN_SHA
    D.mkdir(mode=0o700,exist_ok=True)
    R.mkdir(exist_ok=True)
    src=hashes(P/'SPLIT.md',P/'split.py',P/'common.py',MAP,A22/'src/index.hpp',A22/'src/build.cpp')
    data=list(struct.iter_unpack('<III',gzip.decompress(MAP.read_bytes())))
    banned=set()
    candidates=[]
    n=offset=0
    with DATA.open('rb') as f:
        for d,(source,a,b) in enumerate(data):
            buf=f.read(b-a)
            assert f.read(8)==SEP and b-a==len(buf)
            for m in pat.finditer(buf):
                q,r=m.groups()
                if bytes(1) in q+r:continue
                n+=1
                banned.add(source)
                if not (q+r).isascii() or min(len(words(q)),len(words(r)))<4:continue
                candidates.append((sha256(b'2401'+q+b'\0'+r).digest(),source,d,m.start(1),m.start(2),q,r))
            offset+=b-a+8
        assert not f.read(1) and n==79826
    counts=Counter()
    used=set()
    seen=set()
    rows=defaultdict(list)
    for _,s,d,x,y,q,r in sorted(candidates):
        sig=features(q)|features(r)
        if sig&seen or s in used:continue
        used.add(s)
        seen.update(sig)
        tag=key(s)[-1]&7
        group='held' if tag==0 else 'pilot' if tag==1 else 'train'
        rows[group].append((s,d,x,y,q,r))
    files=['library','library.map','index']
    for k in SETS:
        counts[k]=len(rows[k])
        for name,z in [('q',4),('r',5)]:
            fn=k+'.'+name
            files.append(fn)
            (D/fn).write_bytes(b''.join(row[z]+b'\n' for row in rows[k]))
        files.append(k+'.map')
        (D/(k+'.map')).write_bytes(b''.join(struct.pack('<6I',s,d,x,y,len(q),len(r)) for s,d,x,y,q,r in rows[k]))
    keep=set()
    with DATA.open('rb') as f,(D/'library').open('wb') as out,(D/'library.map').open('wb') as ids:
        for d,(s,a,b) in enumerate(data):
            block=f.read(b-a+8)
            if s not in banned:
                out.write(block)
                ids.write(struct.pack('<II',s,d))
                keep.add(s)
    print(n,len(banned),len(keep),counts,flush=True)
    prepared=cpu()-start
    make('build',A22/'src/build.cpp')
    log=invoke(9,'build',D/'library',D/'index')
    verify(src)
    write('split',dict(sources=src,files=bind(*files),train=TRAIN_SHA,raw=n,eligible=len(candidates),
          removed_sources=len(banned),library_sources=len(keep),groups=counts,prepare_ns=prepared,
          index_log=log,index_bytes=(D/'index').stat().st_size,cpu_ns=cpu()-start))
    print(log)
if __name__=='__main__':main()
