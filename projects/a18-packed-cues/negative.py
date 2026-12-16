"""Use the exact A15 unrelated corpus. Refit both residual networks on it."""
from kit import *
from random import Random


def main():
    start=cpu()
    src=src18(P/'negative.py',A15/'tests/zero.py',RES/'zero.json',P/'src/pack.cpp')
    prev=load('zero')
    verify(prev['sources'])
    w=OUT18/'cold'
    w.mkdir(exist_ok=True)
    rng=Random(140012)
    alphabet=b'bcdfghjklmnpqrsv'
    lut=bytes(alphabet[j&15] for j in range(256))
    for key,mb in [('raw',64),('cal',1)]:
        with (w/key).open('wb') as f:
            for _ in range(256*mb):
                row=rng.randbytes(19*128).translate(lut)
                f.write(b''.join(b'item '+row[i:i+10]+b' links '+row[i+10:i+19]+b'\n'
                                  for i in range(0,len(row),19))+bytes(8))
        assert digest(w/key)==prev['sha'][key]
    run(5,OLD/'fit',w/'raw',7,64,'stream',w/'tree',4096)
    run(5,OLD/'learn',w/'tree.4096',w/'cal',w/'gate')
    for k,h in prev['sha'].items():assert digest(w/k)==h
    r=train(5,900,'long',w,False,[w/'raw',w/'tree.4096',w/'gate',w/'cal'])
    assert r['sha']==prev['table']['sha']
    nums=run(5,WORK/'train',w/'tree.4096',w/'gate',w/'900.long',w/'raw',w/'cal',w/'900',2)
    packed=pack(900,5,w,w)
    verify(src)
    save18('negative',dict(sources=src,sha={f.name:digest(f) for f in w.iterdir() if f.is_file()},
                           pack=packed,train=list(map(int,nums.split())),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
