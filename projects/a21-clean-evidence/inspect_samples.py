"""Show local excerpts for source verification. Never publish the source paragraphs."""
from common21 import *
import struct


def references():
    d=get('coverage')['levels']['all']['groups']
    keys=defaultdict(list)
    for f,group in enumerate(d,1):
        for rank,(n,i,a) in enumerate(group['examples'],1):
            keys[i].append((f,rank,a,n))
    return keys


def main():
    start=cpu()
    keys=references()
    meta=get('freeze')
    p=RES/'rows.gz'
    assert digest(p)==meta['row_sha'] and digest(WORK/'clean.bin')==meta['levels']['all']['sha']
    source=list(struct.iter_unpack('<I',gzip.decompress(p.read_bytes())))
    out=[]
    notes={}
    for i,d in enumerate(docs(WORK/'clean.bin')):
        if i not in keys:continue
        for f,rank,a,n in keys[i]:
            name=f'{f:02}.{rank}'
            out.append(dict(id=name,doc=i,row=source[i][0],pos=a,size=n,sha=sha256(d).hexdigest()))
            notes[name]=[d[max(a-120,0):a].decode(errors='replace'),d[a:a+n].decode(),
                         d[a+n:a+n+120].decode(errors='replace')]
    (WORK/'audit-text.json').write_text(json.dumps(notes,ensure_ascii=False))
    src=hashes(HERE/'inspect_samples.py',RES/'coverage.json',RES/'freeze.json')
    save('samples',dict(sources=src,selected=sorted(out,key=lambda x:x['id']),cpu_ns=cpu()-start))


if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        lo,hi,n=map(int,sys.argv[1:])
        for k,(a,v,b) in sorted(read(WORK/'audit-text.json').items()):
            if lo<=int(k[:2])<=hi:print(k,(a[-n:]+'['+v+']'+b[:n]).replace('\n',' '))
