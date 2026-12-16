"""Check exact binary compactness and real autoregressive samples."""
import json,struct,subprocess,tempfile,hashlib
from pathlib import Path
from run import OUT,HERE,invoke,digest


def check(path,dst):
    x,y=path.read_bytes(),dst.read_bytes()
    head=struct.unpack_from('<4I',x)
    assert struct.unpack_from('<4I',y)==(head[0],3,head[2],0)
    assert len(x)==16+8*head[2] and len(y)==16+4*head[2]
    for node,(word,) in zip(struct.iter_unpack('<IHBB',x[16:]),struct.iter_unpack('<I',y[16:]),strict=True):
        expanded=((word&0xffffff),0,(word>>24)&127,0) if word>>31 else (0,word,0,0)
        assert node==expanded


def one(dst,hist,mode,size):
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        raw=Path(folder)/'sample'
        elapsed,checksum=invoke(23,'./packed',dst,hist,mode,size,raw).stdout.split()
        data=raw.read_bytes()
        assert len(data)==size
        dropped=size-len(data.decode('utf8',errors='ignore').encode('utf8'))
        return dict(wall_ns=int(elapsed),hash=checksum,n=size,invalid_bytes=dropped,
                    sha256=hashlib.sha256(data).hexdigest())


def main():
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-Wall','-Wextra','-Werror',
                    HERE/'src/packed.cpp','-o',OUT/'packed'],check=True)
    ref=json.loads((HERE/'results/decode.json').read_text())['data']
    trials=[]
    for seed in sorted(ref):
        src=OUT/seed/'bit-256.bin'
        dst=OUT/seed/'packed.bin'
        invoke(23,'./packed','pack',src,dst)
        check(src,dst)
        hist=int.from_bytes((OUT/f'{seed}.train').read_bytes()[29:32],'big')
        r=dict(seed=int(seed),bytes=dst.stat().st_size,sha=digest(dst))
        for mode in ['greedy','sample']:
            r[mode]=one(dst,hist,mode,32768)
            assert r[mode]['hash']==ref[seed]['bit-256'][mode]['hash']
        if seed=='600':
            r['long']=[one(dst,hist,'sample',10000000) for _ in range(5)]
            assert len(set(v['sha256'] for v in r['long']))==1
            print(r['long'][0],flush=True)
        trials.append(r)
    data=dict(sources={f:digest(HERE/f) for f in ('src/packed.cpp','src/utf8.hpp','packed.py','results/decode.json')},trials=trials)
    (HERE/'results/packed.json').write_text(json.dumps(data,indent=1)+'\n')
    print(len(trials),'exact conversions, size range',min(x['bytes'] for x in trials),max(x['bytes'] for x in trials))


if __name__=='__main__':
    main()
