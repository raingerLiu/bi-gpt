"""Rebuild the A21 stream directly from the Git map and the verified train split."""
from common21 import *
from tempfile import TemporaryDirectory
import struct


def records():
    p=RES/'final-map.gz'
    assert digest(p)==get('final')['map']
    return struct.iter_unpack('<III',gzip.decompress(p.read_bytes()))


def restore(write=False):
    start=cpu()
    out=get('final')
    verify(out['sources'])
    work=WORK/'final.bin'
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    source=RAW/'train.bin'
    assert digest(source)==read(AUDIT)['splits']['train.bin']['sha256']
    index=iter(records())
    selected=next(index)
    raw=sha256()
    seen=set()
    n=0
    levels={t['docs']:t for t in out['levels'].values()}
    guard=Counter()
    with TemporaryDirectory(dir=WORK) as temp:
        target=Path(temp)/'replay'
        with target.open('wb') as f:
            for i,doc in enumerate(docs(source)):
                if selected is None:break
                assert i<=selected[0]
                stop=-1
                while selected is not None and i==selected[0]:
                    row,a,b=selected
                    assert 0<=a<b<=len(doc) and a>stop
                    assert row<196608 or 720896<=row<991374
                    assert (not a or doc[a-1]==10) and (b==len(doc) or doc[b-1]==10)
                    piece=doc[a:b]
                    assert b'\0' not in piece and piece.decode().encode()==piece
                    k=sha256(piece).digest()
                    assert k not in seen
                    seen.add(k)
                    stop=b
                    f.write(piece+SEP)
                    raw.update(piece+SEP)
                    n+=1
                    if n in levels:
                        assert raw.hexdigest()==levels[n]['sha'] and f.tell()==levels[n]['size']
                        guard['levels']+=1
                    selected=next(index,None)
        assert n==out['levels']['all']['docs'] and selected is None
        assert guard['levels']==len(levels)
        if write:
            if work.exists() and digest(work)!=raw.hexdigest():
                raise ValueError('Unexpected target, move it aside before rebuilding')
            if not work.exists():os.replace(target,work)
        else:assert digest(work)==digest(target)
    return dict(sha=raw.hexdigest(),segments=n,unique=len(seen),levels=len(levels),cpu_ns=cpu()-start)


if __name__=='__main__':
    if sys.argv[1:]==['--verify']:
        result=restore()
        save('restore',dict(sources=hashes(HERE/'materialize.py',RES/'final.json',AUDIT),**result))
    elif not sys.argv[1:]:result=restore(True)
    else:raise SystemExit('Expected --verify or no arguments')
    print(result)
