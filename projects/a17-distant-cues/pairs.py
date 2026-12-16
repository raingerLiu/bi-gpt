"""First admissible pair for each suffix, before checking any predictions."""
from lib import *
import gzip,struct


def make(documents):
    seen={}
    pairs=[]
    for i,row in enumerate(documents):
        for j in range(64,len(row)-3):
            key=row[j-11:j]
            tag=seen.get(key,False)
            if tag is None:continue
            if not tag:
                seen[key]=i,j
                continue
            k,p=tag
            other=documents[k]
            if k==i or row[j]==other[p] or row[j-64:j]==other[p-64:p]:continue
            seen[key]=None
            no_doc=int(key[-3:] not in row[j-64:j-1] and key[-3:] not in other[p-64:p-1])
            common=11
            while common<64 and row[j-common-1]==other[p-common-1]:common+=1
            pairs.append((k,p,i,j,other[p],row[j],no_doc,common))
    return pairs


def main():
    start=cpu()
    g=sys.argv[1]
    assert g in ['dev','hold']
    name='pilot-fit' if g=='dev' else 'fit'
    fit=get17(name)
    verify(fit['sources'])
    paths=[THIS/'pairs.py',LOG/f'{name}.json']
    if g=='hold':
        paths.append(LOG/'data.json')
        file,meta=WORK/'hold.eval',get17('data')['hold']
    else:file,meta=OLD/'dev.eval',read(A14/'results/data.json')['groups']['dev']
    assert digest(file)==meta['sha']
    docs=file.read_bytes().split(bytes(8))
    assert docs.pop()==b'' and all(d and 0 not in d for d in docs)
    rows=make(docs)
    buf=b''.join(struct.pack('<4I4B',*x) for x in rows)
    p=WORK/f'{g}.pairs'
    p.write_bytes(buf)
    out=LOG/f'{g}.pairs.gz'
    out.write_bytes(gzip.compress(buf,mtime=0))
    n=sum(x[6] for x in rows)
    if g=='dev':assert len(rows)==68806 and n==52554
    print(g,len(rows),n)
    put17(g+'-pairs',dict(sources=src17(*paths),count=len(rows),clean=n,meta=meta,sha=digest(p),
                          packed=digest(out),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
