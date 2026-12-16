from kit import *
sys.path.insert(0,str(A17))
from score import PAIR
import numpy as np,gzip
from concurrent.futures import ThreadPoolExecutor
ARMS18=['base','near','quant','joint','shuffle','full']
CUES=['joint','exchange','mix','quant']


def run_one(s,g,core,fit,net):
    check17(s,net)
    p=OUT18/f'{s}.pack'
    assert digest(p)==fit['sha']
    suf=f'{s}.{g}'
    txt,raw=[OUT18/f'{suf}.{k}' for k in ('txt','raw')]
    path=(OLD if g=='dev' else WORK)/f'{g}.eval'
    pos=WORK/f'{g}.pairs'
    meta=get17(g+'-pairs')
    assert digest(path)==meta['meta']['sha'] and digest(pos)==meta['sha']
    run(core,OUT18/'eval',*base17(s),WORK/f'{s}.far',WORK/f'{s}.near',p,path,pos,txt,raw)
    docs=[[int(row[0]),*map(float,row[1:])] for row in map(str.split,txt.read_text().splitlines())]
    n=sum(row[0] for row in docs)
    assert n==meta['meta']['size']
    pairs=np.fromfile(pos,dtype=PAIR)
    target=pairs['target'][pairs['clean']==1]
    v=np.fromfile(raw,dtype=[('pred','u1',(4,)),('bpb','<f8',(4,))]).reshape(-1,2)
    assert len(v)==len(target)==meta['clean']
    pred=v['pred']
    assert np.array_equal(pred[:,:,0],pred[:,::-1,1])
    assert np.array_equal(pred[:,0,3],pred[:,1,3])
    table={}
    for j,k in enumerate(CUES):
        hit=pred[:,:,j]==target
        table[k]=dict(bpb=float(v['bpb'][:,:,j].mean()),correct=int(hit.sum()),joint=int(hit.all(1).sum()),
                      reverse=int((pred[:,:,j]==target[:,::-1]).all(1).sum()),
                      changed=int((pred[:,0,j]!=pred[:,1,j]).sum()))
    diffs=(v['bpb'][:,:,1:]-v['bpb'][:,:,:1]).mean(1)
    out=R/f'{suf}.gz'
    out.write_bytes(gzip.compress(pred.tobytes()+np.rint(1e6*diffs).astype('<i4').tobytes()+v[:128].tobytes(),mtime=0))
    text={k:sum(r[1+i] for r in docs)/n for i,k in enumerate(ARMS18)}
    print(s,g,text,table['joint'],table['exchange'],flush=True)
    return dict(seed=s,group=g,docs=docs,text=text,cue=table,n=len(v),sha=digest(out),raw=digest(raw))


def main():
    start=cpu()
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['freeze']
    name='pilot-fit' if pilot else 'fit'
    fit=read18(name)
    verify(fit['sources'])
    nets=get17(name)['trials']
    files=[P/'evaluate.py',P/'src/eval.cpp',R/f'{name}.json',LOG/'dev-pairs.json',A17/'score.py']
    if not pilot:
        verify(read18('pilot')['sources'])
        files.extend([R/'pilot.json',LOG/'hold-pairs.json'])
    src=src18(*files)
    build18('eval')
    def work(i):
        return [run_one(s,g,(5,7)[i],fit['trials'][str(s)],nets[s-900])
                for s in SEEDS[i::2] for g in ['dev','hold'] if (s,g)!=(900,'dev')]
    if pilot:trials=[run_one(900,'dev',5,fit['trials']['900'],nets[0])]
    else:
        with ThreadPoolExecutor(2) as ex:trials=read18('pilot')['trials']+sum(ex.map(work,[0,1]),[])
    verify(src)
    save18('pilot' if pilot else 'score',dict(sources=src,trials=trials,arms=ARMS18,cues=CUES,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
