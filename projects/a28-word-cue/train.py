from kit28 import *
MODELS=['cap','recent','cap.wrong']
def pinned():
    v=read28('train')
    verify(v['sources'])
    for name,h in v['files'].items():assert digest(W28/name)==h
    verify_models(['many'])
    return v
def main():
    t=cpu()
    src=sources28(HERE28/'train.py',HERE28/'src/link.hpp',HERE28/'src/learn.cpp',R28/'emit.json',HERE28/'TABLE.md')
    emission=read28('emit')
    verify(emission['sources'])
    check('data','base','cal')
    for k in ['base','cal']:assert digest(W28/(k+'.q16'))==emission['logs'][k]['sha']
    compile28('learn')
    logs={}
    for m in MODELS[:2]:
        log=list(map(int,invoke(5,W28/'learn',m,D/'base',W28/'base.q16',D/'cal',W28/'cal.q16',W28/m).split()))
        assert len(log)==28 and log[7]<=6*1024**2
        logs[m]=log
        print(m,log,flush=True)
    assert logs['recent'][0]==logs['cap'][0]
    verify(src)
    record('train',dict(sources=src,logs=logs,files={m:digest(W28/m) for m in MODELS},cpu_ns=cpu()-t))
if __name__=='__main__':main()
