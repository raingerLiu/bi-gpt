from common25 import *
import mmap

def main():
    t=cpu()
    src=bind(P/'split.py',P/'SPLIT.md',MAP)
    assert digest(DATA)==TRAIN_SHA
    groups=defaultdict(list)
    offset=0
    for d,(s,lo,hi) in enumerate(struct.iter_unpack('<III',gzip.decompress(MAP.read_bytes()))):
        groups[s].append((d,offset,hi-lo))
        offset+=hi-lo+8
    assert offset==DATA.stat().st_size and len(groups)==466612
    order=iter(sorted(groups,key=lambda s:hashlib.sha256(f'a25.{s}'.encode()).digest()))
    stats={}
    manifest={}
    seen=set()
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as stream:
        for key,limit in [('base',64*M),('cal',M),('dev',0),('pilot',0),('pool1',0),('pool2',0)]:
            entries=[]
            n=ndocs=0
            with (D/key).open('wb') as out:
                while (n<limit if limit else ndocs<1024):
                    s=next(order)
                    ndocs+=1
                    for d,start,size in groups[s]:
                        if limit and n==limit:break
                        end=min(size,limit-n) if limit else size
                        buf=stream[start:start+end]
                        assert stream[start+size:start+size+8]==SEP and bytes(1) not in buf and end
                        sha=hashlib.sha256(buf).digest()
                        assert sha not in seen
                        seen.add(sha)
                        out.write(buf+SEP)
                        entries.append([s,d,start,end])
                        n+=end
            manifest[key]=entries
            stats[key]=dict(n=n,sources=ndocs,segments=len(entries))
        n=0
        with (D/'small').open('wb') as out:
            for s,d,start,size in manifest['base']:
                size=min(size,8*M-n)
                out.write(stream[start:start+size]+SEP)
                n+=size
                if n==8*M:break
    out=R/'segments.gz'
    out.write_bytes(gzip.compress(json.dumps(manifest,separators=(',',':')).encode(),mtime=0))
    print(stats,flush=True)
    save('data',dict(sources=src,train=TRAIN_SHA,files=files(*stats,'small'),sha=digest(out),stats=stats,cpu_ns=cpu()-t))

if __name__=='__main__':main()
