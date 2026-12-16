from kit28 import *
import sample
def dump(k,v):
    p=R28/(k+'.gz')
    p.write_bytes(gzip.compress(json.dumps(v,separators=(',',':')).encode(),mtime=0))
    return digest(p)
def restore(k):
    p=R28/(k+'.gz')
    assert digest(p)==read28('fresh')['sha'][k]
    return json.loads(gzip.decompress(p.read_bytes()))
def main():
    t=cpu()
    src=sources28(HERE28/'fresh.py',A27/'sample.py',MAP,R/'segments.gz',RES/'extra.gz',R27/'sample.json')
    a=check27('sample')
    assert digest(DATA)==TRAIN_SHA and digest(RES/'extra.gz')==get('setup')['sha']
    index=list(struct.iter_unpack('<III',gzip.decompress(MAP.read_bytes())))
    order=sorted({s for s,_,_ in index},key=lambda s:hashlib.sha256(f'a25.{s}'.encode()).digest())
    edge=a['skip']+a['source_count']
    assert edge==44891
    prev=set(order[:edge])
    assert {s for rows in manifest().values() for s,*_ in rows}<=prev
    assert {s for s,*_ in json.loads(gzip.decompress((RES/'extra.gz').read_bytes()))}<=prev
    assert {s for pair in unzip('pairs',a['sha']) for s,*_ in pair}<=prev
    selected=order[edge:edge+32768]
    hold=order[edge+32768:edge+32768+2048]
    # Execute the frozen extractor on the next slice, changing only its source range.
    code=(A27/'sample.py').read_text()
    assert code.count('keep=set(order[:16384])')==1
    code=code.replace('keep=set(order[:16384])','keep=set(order[16384:16384+32768])')
    env={'__name__':'replay'}
    exec(compile(code,str(A27/'sample.py'),'exec'),env)
    cases,raw,unique,_=env['make']()
    assert len({s for pair in cases for s,*_ in pair})==2*len(cases)
    assert {s for pair in cases for s,*_ in pair}<=set(selected)
    entries=defaultdict(list)
    cursor=0
    for d,(s,x,y) in enumerate(index):
        entries[s].append((s,d,cursor,y-x))
        cursor+=y-x+8
    bins={}
    known=set()
    for name in ['base','cal']:
        known.update(hashlib.sha256(v).digest() for v in (D/name).read_bytes().split(SEP)[:-1])
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as stream:
        for i,key in enumerate(['first','second']):
            rows=[v for s in hold[i*1024:(i+1)*1024] for v in entries[s]]
            with (W28/key).open('wb') as out:
                for s,d,x,n in rows:
                    buf=stream[x:x+n]
                    h=hashlib.sha256(buf).digest()
                    assert h not in known
                    known.add(h)
                    out.write(buf+SEP)
            bins[key]=rows
    sha={'pairs':dump('pairs',cases),'segments':dump('segments',bins)}
    lengths=Counter(a[5]-a[4] for a,b in cases)
    print(len(cases),sum(v for n,v in lengths.items() if n>=21),[sum(r[3] for r in rows) for rows in bins.values()])
    verify(src)
    record('fresh',dict(sources=src,edge=edge,sha=sha,lengths=lengths,pairs=len(cases),raw=raw,unique=unique,
                        files={k:digest(W28/k) for k in bins},cpu_ns=cpu()-t))
if __name__=='__main__':main()
