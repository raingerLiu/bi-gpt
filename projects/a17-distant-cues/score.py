"""A17 pair and whole-document primary comparisons."""
from lib import *
from concurrent.futures import ThreadPoolExecutor
import gzip,numpy as np

TEXT=['base','far','near','shuffle','slice','word']
TESTS=[size+'_'+k for size in ['full','cut'] for k in ['base','far','near','exchange','mix']]+[
       'local_base','local_far','local_near','perm_base','perm_far']
PAIR=np.dtype([('positions','<u4',(4,)),('target','u1',(2,)),('clean','u1'),('common','u1')])
PRED=np.dtype([('output','u1'),('own','<f8'),('opposite','<f8')])
RECORD=np.dtype([('flags','u1'),('scores',PRED,(len(TESTS),))])


def summarize(pairs,records):
    flags=records['flags']
    y=pairs['target']
    r=records['scores']
    own,other,pred=[r[k] for k in ['own','opposite','output']]
    assert (own>0).all() and (other>0).all()
    clean=pairs['clean']==1
    full=(flags&2).sum(1)==0
    assert not (flags[clean]&4).any()
    assert np.array_equal(r[:,:,10],r[:,:,11])
    assert (pred[:,0,10:13]==pred[:,1,10:13]).all()
    assert (pred[clean,0,5]==pred[clean,1,5]).all() and (pred[clean,0,7]==pred[clean,1,7]).all()
    assert np.array_equal(own[clean,:,8],other[clean,::-1,6])
    assert np.array_equal(pred[clean,:,8],pred[clean,::-1,6])
    joint=(pred==y[:,:,None]).all(1)
    reverse=(pred==y[:,::-1,None]).all(1)
    changes=pred[:,0]!=pred[:,1]
    result={}
    masks=dict(all=np.ones(len(pairs),bool),clean=clean,full=full,
               novel=clean&((flags&1).sum(1)==0),exact11=clean&(pairs['common']==11),
               same15=clean&(pairs['common']>=15),same23=clean&(pairs['common']>=23),
               both_words=clean&((flags&8).sum(1)==16))
    for k,mask in masks.items():
        n=int(mask.sum())
        assert n
        stats=dict(n=n)
        for j,t in enumerate(TESTS):
            stats[t]=dict(bpb=float(own[mask,:,j].mean()),swap=float(other[mask,:,j].mean()),
                      joint=int(joint[mask,j].sum()),reverse=int(reverse[mask,j].sum()),
                      changed=int(changes[mask,j].sum()),correct=int((pred[mask,:,j]==y[mask]).sum()))
        result[k]=stats
    return result


def evaluate(info,s,g,core):
    check(s)
    for k,v in info['nets'].items():assert digest(WORK/f'{s}.{k}')==v['sha']
    p=get17(g+'-pairs')
    pos=WORK/f'{g}.pairs'
    data=(OLD if g=='dev' else WORK)/f'{g}.eval'
    assert digest(data)==p['meta']['sha'] and digest(pos)==p['sha']
    train=OLD/f'{s}.64.all'
    assert digest(train)==read(A14/'results/data.json')['pools'][str(s)]['levels']['64']['all']
    prefix=WORK/f'{s}.{g}'
    txt,binfile=Path(str(prefix)+'.txt'),Path(str(prefix)+'.raw')
    run(core,WORK/'eval',*base17(s),WORK/f'{s}.far',WORK/f'{s}.near',data,pos,train,txt,binfile)
    docs=[[int(x[0]),int(x[1]),*map(float,x[2:])] for x in map(str.split,txt.read_text().splitlines())]
    n=sum(t[0] for t in docs)
    assert n==p['meta']['size'] and len(docs)==p['meta']['docs']
    if g=='dev':
        ref=RESULT/'docs.json.gz'
        assert digest(ref)==get('measure')['sha']
        old=next(x for x in json.loads(gzip.decompress(ref.read_bytes())) if x['seed']==s and x['group']==g)
        for x,y in zip(docs,old['docs'],strict=True):assert abs(x[2]-y[-1])<1e-9*x[0]
    pairs=np.fromfile(pos,dtype=PAIR)
    raw=np.fromfile(binfile,dtype=RECORD).reshape(-1,2)
    assert len(pairs)==p['count']==len(raw)
    groups=summarize(pairs,raw)
    text={k:sum(r[2+i] for r in docs)/n for i,k in enumerate(TEXT)}
    # Exact actions, all greedy outputs and paired loss contrasts. Keep doubles
    # for a sample; use integer microbits per byte for the four main contrasts.
    loss=raw['scores']['own']
    diffs=np.stack([loss[:,:,j]-loss[:,:,6] for j in [5,7,8,9]],axis=2).mean(1)
    packed=np.rint(diffs*1e6).astype('<i4')
    out=LOG/f'{s}.{g}.gz'
    buf=raw['flags'].tobytes()+raw['scores']['output'].tobytes()+packed.tobytes()+raw[:128].tobytes()
    out.write_bytes(gzip.compress(buf,compresslevel=5,mtime=0))
    check(s)
    print(s,g,text,groups['clean']['cut_far'],flush=True)
    return dict(seed=s,group=g,docs=docs,sha=digest(out),raw=digest(binfile),groups=groups,text=text)


def main():
    start=cpu()
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['freeze']
    name='pilot-fit' if pilot else 'fit'
    fit=get17(name)
    verify(fit['sources'])
    files=[THIS/'src/eval.cpp',THIS/'score.py',LOG/f'{name}.json',LOG/'dev-pairs.json',RESULT/'measure.json']
    if not pilot:
        files+=[LOG/'pilot.json',LOG/'hold-pairs.json',LOG/'data.json']
        verify(get17('pilot')['sources'])
    src=src17(*files)
    compile17('eval')
    if pilot:
        trials=[evaluate(fit['trials'][0],900,'dev',1)]
    else:
        def work(i):
            return [evaluate(fit['trials'][s-900],s,g,(1,9)[i]) for s in SEEDS[i::2] for g in ['dev','hold']
                    if (s,g)!=(900,'dev')]
        with ThreadPoolExecutor(2) as ex:
            trials=get17('pilot')['trials']+sum(ex.map(work,[0,1]),[])
    verify(src)
    output=dict(sources=src,arms=TEXT,tests=TESTS,trials=trials)
    if pilot:
        t=trials[0]
        clean=t['groups']['clean']
        v=clean['cut_far']
        output['advance']=v['bpb']<clean['cut_exchange']['bpb'] and v['joint']>v['reverse'] and t['text']['far']<=t['text']['base']
        print('advance',output['advance'])
    put17('pilot' if pilot else 'score',dict(output,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
