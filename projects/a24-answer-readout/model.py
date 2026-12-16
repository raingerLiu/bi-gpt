from common import *
MODES=['full','blind','shuffle','static','wrong']

def main():
    start=cpu()
    src=hashes(P/'LEARN.md',P/'model.py',P/'src/read.cpp',P/'common.py',R/'targets.json',
               R/'train_frozen.json',R/'held_frozen.json',A22/'src/index.hpp')
    pin('targets','targets')
    for k in ('train','held'):pin(k+'_frozen',k+'7.win')
    pin('split','library','index','train.q','held.q')
    make('read')
    train={}
    pred={}
    files=[]
    for mode in MODES[:3]:
        path=mode+'.bin'
        log=invoke(23,'read',D/'library',D/'index',D/'train.q',D/'train7.win',D/'targets',mode,D/path,'-')
        assert log[-1]<6*1024**2
        train[mode]=log
        files.append(path)
        print(mode,log,flush=True)
    weights=bind(*files)
    for mode in MODES:
        path=('full' if mode=='wrong' else mode)+'.bin'
        out=mode+'.out'
        log=invoke(23,'read',D/'library',D/'index',D/'held.q',D/'held7.win','-',mode,D/path,D/out)
        assert log[-1]<6*1024**2
        data=(D/out).read_text().splitlines()
        v=sorted(int(x.split()[0]) for x in data)
        assert len(v)==fetch('split')['groups']['held']
        pred[mode]=dict(log=log,mean=sum(v)//len(v),median=v[len(v)//2],p95=v[(len(v)*95-1)//100])
        print(mode,pred[mode],flush=True)
        files.append(out)
    assert weights==bind(*weights)
    verify(src)
    write('model',dict(sources=src,files=bind(*files),train=train,pred=pred,cpu_ns=cpu()-start))
if __name__=='__main__':main()
