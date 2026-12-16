from lab30 import *
def confirm():
    pinned()
    memory=stage('memory')
    for k,v in memory['models'].items():assert digest(W30/(k+'.bin'))==v['sha']
def main():
    t=cpu()
    src=src30(P30/'gate.py',P30/'src/choice.hpp',P30/'src/fit30.cpp',R30/'memory.json')
    confirm()
    check('data','cal')
    build30('fit30')
    logs={}
    for k in ['main','frequency']:
        path=W30/(k+'.gate')
        lines=invoke(5,W30/'fit30',*baseline(),W28/'cap',W30/(k+'.bin'),D/'cal',path).splitlines()
        log=list(map(int,lines[0].split()))
        assert len(log)==15 and log[-1]<6*1024**2 and len(lines)==769
        print(k,log,flush=True)
        logs[k]=dict(log=log,sha=digest(path),leaves=[list(map(int,x.split())) for x in lines[1:]])
    verify(src)
    write30('gate',dict(sources=src,logs=logs,cpu_ns=cpu()-t))
if __name__=='__main__':main()
