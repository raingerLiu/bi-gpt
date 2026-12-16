from common import *

def main():
    t=cpu()
    parts=[P/'src'/f'{x}.cpp' for x in ['windows','read','pipeline']]
    src=hashes(P/'timing.py',*parts,R/'model.json',R/'held_frozen.json')
    pin('model','full.bin','full.out')
    pin('split','library','index','library.map','held.q')
    pin('held_frozen','held7.win')
    merged='\n'.join(p.read_text().split('int main(')[0].split('struct Pair{')[0] for p in parts[:2])+'\n'+parts[2].read_text()
    (D/'pipeline.cpp').write_text(merged)
    make('pipeline',D/'pipeline.cpp')
    logs=[]
    times=[]
    for i in range(3):
        log=invoke(23,'pipeline',D/'library',D/'index',D/'library.map',D/'held.q',D/'full.bin',D/'stream.out')
        v=[]
        with (D/'stream.out').open() as f,(D/'full.out').open() as ref:
            for line,expected in zip(f,ref,strict=True):
                dt,content=line.split(' ',1)
                assert content==expected.split(' ',1)[1]
                v.append(int(dt))
        assert len(v)==3458 and log[-1]<6*1024**2
        times+=v
        logs.append(dict(log=log,mean=sum(v)//len(v),median=sorted(v)[len(v)//2]))
        print(logs[-1],flush=True)
    times.sort()
    verify(src)
    write('pipeline',dict(sources=src,runs=logs,queries=len(times),mean=sum(times)//len(times),
          median=times[len(times)//2],p95=times[(len(times)*95-1)//100],cpu_ns=cpu()-t))
if __name__=='__main__':main()
