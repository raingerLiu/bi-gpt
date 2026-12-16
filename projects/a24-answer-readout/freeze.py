from common import *
def main(group,bits):
    t=cpu()
    src=hashes(P/'PLAN.md',P/'freeze.py',P/'src/windows.cpp',P/'common.py',A22/'src/index.hpp',R/'split.json')
    assert group in SETS
    if group=='pilot':assert bits==[5,7,9]
    else:
        assert bits==[fetch('signal')['selected']] and (P/'LEARN.md').exists()
        src.update(hashes(R/'signal.json',P/'LEARN.md'))
    pin('split','library','index','library.map',group+'.q')
    make('windows')
    logs={}
    files=[]
    for b in bits:
        name=group+str(b)+'.win'
        log=invoke(23,'windows',D/'library',D/'index',D/'library.map',D/(group+'.q'),D/name,b)
        assert log[-1]<6*1024**2
        times=[]
        for line in (D/name).read_text().splitlines():
            ns,visits,n,*v=map(int,line.split())
            assert n<=8 and len(v)==5*n and visits<=2<<b
            times.append(ns)
        times.sort()
        assert len(times)==fetch('split')['groups'][group]
        logs[b]=dict(log=log,mean=sum(times)//len(times),median=times[len(times)//2],p95=times[(len(times)*95-1)//100])
        files.append(name)
        print(b,logs[b],flush=True)
    verify(src)
    write(group+'_frozen',dict(sources=src,files=bind(*files),logs=logs,cpu_ns=cpu()-t))
if __name__=='__main__':main(sys.argv[1],list(map(int,sys.argv[2:])))
