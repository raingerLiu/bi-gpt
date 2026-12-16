from freeze30 import *
def choices(buf):
    assert len(buf)==19
    result=[buf[:4]]
    for i in (4,9,14):
        assert buf[i]<3
        result.append(buf[i+1:i+5] if buf[i]==2 else buf[:4])
    return result+[buf[i:i+4] for i in (5,10,15)]

def masks(blob,labels,paired):
    rows=[]
    for i,y in enumerate(labels):
        raw=blob[i*19:i*19+19]
        preds=choices(raw)
        if paired:
            preds=[p.lower() for p in preds]
            y=y.lower()
        row=[int(p[:3]==y[:3]) for p in preds]
        if paired:row.extend(int(p[:3]==labels[i^1][:3].lower()) for p in preds)
        row.extend(raw[j] for j in (4,9,14))
        rows.append(row)
    assert len(rows)*19==len(blob)
    return np.asarray(rows,dtype=np.uint8)

def decode(raw,k):
    cols=17 if k=='natural' else 10
    return np.frombuffer(bytes.fromhex(raw[k]['masks']),dtype='u1').reshape(-1,cols).astype(int)
def analyze(raw,n):
    groups={}
    for k in ('natural','long','body'):
        paired=k!='body'
        a=decode(raw,'natural' if paired else 'body')
        if k=='long':a=a[:2*n]
        b=a[:,:7]
        result={}
        for j,m in enumerate(SCHEMES):
            counts=dict(own=int(sum(b[:,j])),won=int(((b[:,j]==1)&(b[:,0]==0)).sum()),
                        lost=int(((b[:,j]==0)&(b[:,0]==1)).sum()))
            if paired:
                counts.update(swap=int(a[:,7+j].sum()),net=float((a[:,j]-a[:,7+j]).mean()),
                              both=int(b[:,j].reshape(-1,2).all(1).sum()))
            result[m]=counts
        extra=dict(total=len(a),proposals=[int((r!=0).sum()) for r in a[:,-3:].T],accepted=[int((r==2).sum()) for r in a[:,-3:].T],
                   possible=int((b[:,0]|b[:,4]).sum()),missed=int(((b[:,0]==0)&(b[:,4]==1)&(a[:,-3]==1)).sum()))
        if paired:
            diff=b-a[:,7:14]
            extra['oracle_net']=float(np.maximum(diff[:,0],diff[:,4]).mean())
            if k=='long':
                paired_delta=(diff[:,1:2]-diff[:,[0,2,3]]).reshape(-1,2,3).sum(axis=1)
                rng=np.random.default_rng(3001)
                means=[]
                for _ in range(100):
                    indices=rng.integers(n,size=(100,n))
                    means.extend(paired_delta[indices].sum(axis=1)/len(a))
                ci=np.percentile(means,[2.5,97.5],axis=0)
                extra['comparisons']={x:dict(change=float(paired_delta[:,j].sum()/len(a)),ci=ci[:,j].tolist())
                    for j,x in enumerate(SCHEMES[i] for i in (0,2,3))}
        groups[k]=dict(**extra,results=result)
    c=groups['long']['comparisons']
    p=groups['long']['results']
    q=groups['body']['results']
    tests=dict(own=p['main']['own']>=p['plain']['own'],delta=c['plain']['change']>=.002,
               intervals=all(r['ci'][0]>0 for r in c.values()),body=q['plain']['own']-q['main']['own']<=groups['body']['total']*.01)
    return dict(groups=groups,tests=tests,passed=all(tests.values()))

def main():
    t=cpu()
    src=src30(P30/'evaluate30.py',R30/'data.json',R30/'frozen.json',R29/'eval.json',A26/'qa.py',*PATHS)
    verify30()
    data=stage('data')
    refs=unzip30('sources',data['sha'])
    assert digest(DATA)==TRAIN_SHA
    assert all((a[5]-a[4]>=21)==(i<data['long']) for i,(a,b) in enumerate(refs['cases']))
    target=[y for v in natural(refs['cases']) for y in v[2:]]
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mem:
        body=[mem[x+i:x+i+4] for s,d,x,i in refs['body']]
    raw={}
    frozen=stage('frozen')
    for k,fn in [('body','body.choices'),('natural','natural.choices'),('qa','qa.qa'),('responses','qa.responses')]:
        path=W30/fn
        assert digest(path)==frozen['logs'][k]
        buf=path.read_bytes()
        raw[k]=dict(out=buf.hex())
        if k in ['body','natural']:
            raw[k]['masks']=masks(buf,target if k=='natural' else body,k=='natural').tobytes().hex()
    qs=bank()
    output={m:{} for m in SCHEMES}
    text=bytes.fromhex(raw.pop('responses')['out'])
    qrows=bytes.fromhex(raw['qa']['out'])
    for i,q in enumerate(sum(qs.values(),[])):
        proposals=choices(qrows[19*i:19*i+19])
        for j,m in enumerate(SCHEMES):
            start=64*(i*7+j)
            v=text[start:start+64]
            assert v[:4]==proposals[j]
            output[m][q['id']]=v.decode()
    old=check29('eval')['qa']
    assert output['plain']==old['plain']
    output.update(static=old['static'],cold=old['cold'])
    scores=grades(qs,output)
    result=analyze(raw,data['long'])
    for k,v in result['groups'].items():print(k,v)
    for k,v in scores.items():print(k,{m:(len(x['substring']),len(x['bounded'])) for m,x in v.items()})
    verify(src)
    write30('eval',dict(sources=src,**result,scores=scores,qa=output,sha=zip30('records',raw),cpu_ns=cpu()-t))
if __name__=='__main__':main()
