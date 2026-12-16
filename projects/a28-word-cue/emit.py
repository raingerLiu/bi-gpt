from kit28 import *
def main():
    t=cpu()
    src=sources28(HERE28/'src/emit.cpp',HERE28/'emit.py',R/'data.json')
    check('data','cal','base')
    verify_models(['many'])
    compile28('emit')
    logs={}
    for k in ('cal','base'):
        path=W28/(k+'.q16')
        n,ns=map(int,invoke(5,W28/'emit',*baseline(),D/k,path).split())
        assert n==load('data')['stats'][k]['n'] and path.stat().st_size==n*16
        logs[k]=dict(sha=digest(path),ns=ns,n=n)
        print(k,logs[k],flush=True)
    verify_models(['many'])
    verify(src)
    record('emit',dict(sources=src,logs=logs,cpu_ns=cpu()-t))
if __name__=='__main__':main()
