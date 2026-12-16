from freeze30 import *
def main():
    t=cpu()
    src=src30(P30/'timing30.py',P30/'freeze30.py',R30/'frozen.json')
    verify30()
    build30('read30')
    frozen=stage('frozen')
    choice=W30/'body.choices'
    assert digest(choice)==frozen['logs']['body']
    expected=choice.read_bytes()
    logs=[list(map(int,r.split())) for r in run30('body','bench').splitlines()]
    files=[W30/('body.bench'+str(i)) for i in range(4)]
    assert len(logs)==4 and len({digest(p) for p in files[1:]})==1
    buf=files[1].read_bytes()
    assert len(buf)==8192*64 and buf.decode().encode()==buf
    for i in range(8192):
        a=19*i
        if expected[a+4]==2:a+=5
        assert buf[i*64:i*64+4]==expected[a:a+4]
    assert all(sum(x==2 for x in expected[4::19])==r[1] for r in logs[1:])
    verify(src)
    print(logs,flush=True)
    write30('timing',dict(sources=src,logs=logs,sha=digest(files[1]),us=median(r[2] for r in logs[1:])/len(buf)/1000,cpu_ns=cpu()-t))
if __name__=='__main__':main()
