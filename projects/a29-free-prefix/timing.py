from kit29 import *
def main():
    start=cpu()
    src=sources29(P29/'timing.py',P29/'src/time29.cpp',P29/'src/beam.hpp',R29/'freeze.json',R28/'timing.json',A26/'bench.py')
    pinned()
    frozen=check29('freeze')
    assert digest(W29/'body')==check29('data')['inputs']['body']
    assert digest(W28/'prompt')==hashlib.sha256((D/'small').read_bytes()[:32]+SEP).hexdigest()
    (W29/'long').write_bytes(bytes([32])+(W28/'prompt').read_bytes()[:32])
    compile29('time29')
    result={}
    for name,source in [('short','body'),('long','long')]:
        pre=W29/('timing.'+name)
        raw=invoke(23,W29/'time29',*baseline(),W28/'cap',W29/source,name,pre)
        rows=[list(map(int,x.split())) for x in raw.splitlines()]
        files=[Path(str(pre)+str(i)) for i in range(4)]
        assert len(rows)==4 and len({digest(p) for p in files[1:]})==1
        v=files[1].read_bytes()
        assert len(v)==10**7 and v.decode().encode()==v
        info=dict(warmup=rows[0],logs=rows[1:],sha=digest(files[1]),us=median(x[0] for x in rows[1:])/1e10)
        if name=='short':
            target=W29/'mix.body.out'
            assert digest(target)==frozen['logs']['mix']['body']['sha']
            buf=target.read_bytes()
            assert all(v[i*64:i*64+4]==buf[(i%8192)*36:(i%8192)*36+4] for i in range(156250))
            info.update(distinct=len({v[i:i+64] for i in range(0,8192*64,64)}))
        else:info.update(diversity(v))
        result[name]=info
        print(name,info,flush=True)
    verify(src)
    pinned()
    write29('timing',dict(sources=src,core=23,results=result,cpu_ns=cpu()-start))
if __name__=='__main__':main()
