from signal24 import *

def valid_words(qs,rs,passages,lib,k=4):
    keys=set(map(stem,qs))
    lookup={w for w in rs if lib.useful(w) and stem(w) not in keys}
    blocked=grams(qs,k)|grams(rs,k)
    result=set()
    for passage in passages:
        if blocked.isdisjoint(grams(passage,k)):result.update(lookup.intersection(passage))
    return result

def main():
    start=cpu()
    src=hashes(P/'targets.py',P/'signal24.py',P/'LEARN.md',R/'train_frozen.json')
    pin('train_frozen','train7.win')
    pin('split','train.q','train.r','library','index','library.map')
    lib=Library()
    q,r=inputs('train')
    pairs=shifts(q,r)
    counts=[0,0]
    with (D/'train7.win').open() as f,(D/'targets').open('wb') as out:
        for i,(qs,line,idx) in enumerate(zip(q,f,pairs,strict=True)):
            passages=[words(p) for p,_ in lib.passages(line)]
            for j in (0,1):
                targets=valid_words(qs,r[idx[j]],passages,lib)
                counts[j]+=bool(targets)
                out.write(str(len(targets)).encode()+b' '+b' '.join(sorted(targets))+b'\n')
    verify(src)
    write('targets',dict(sources=src,files=bind('targets'),counts=counts,cpu_ns=cpu()-start))
    print(counts)
if __name__=='__main__':main()
