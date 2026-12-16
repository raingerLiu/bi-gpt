from score import *
def pair_stats(rows):
    a=np.asarray(rows)
    out={}
    net=[]
    for j,m in enumerate(ALL):
        xx,xy,yx,yy=a[:,7+4*j:11+4*j].T
        right=(xx<yx)&(yy<xy)
        inverted=(xx>yx)&(yy>xy)
        hit=right.astype(np.int32)-inverted
        branch=a[:,3+j]
        net.append(hit)
        out[m]=dict(n=len(a),both=int(right.sum()),inverted=int(inverted.sum()),tie=int(((xx==yx)&(xy==yy)).sum()),
                    net=float(hit.mean()),margin=float(((yx-xx)+(xy-yy)).mean()/2),
                    pos=int((branch>0).sum()),neg=int((branch<0).sum()),prefix=int((a[:,2]<0).sum()))
    flags=[int(np.count_nonzero(a[:,0].astype(np.int32)&(1<<k))) for k in range(12)]
    return dict(models=out,flags=flags),np.array(net).T

def boot(net):
    rng=np.random.default_rng(2801)
    names=['base','recent','cap.wrong']
    delta=net[:,1:2]-net[:,[0,2,3]]
    samples=[]
    for _ in range(100):
        v=rng.integers(0,len(net),(100,len(net)))
        samples.extend(delta[v].mean(axis=1))
    ci=np.percentile(samples,[2.5,97.5],axis=0)
    return {k:dict(delta=float(delta[:,i].mean()),interval=ci[:,i].tolist()) for i,k in enumerate(names)}
def corpus(sets,rows,manifest):
    sources=defaultdict(lambda:np.zeros(10))
    for k in sets:
        for (s,d,x,n),r in zip(manifest[k],rows[k],strict=True):
            assert r[0]==n
            sources[s]+=r
    mat=np.array(list(sources.values()))
    values=mat.sum(axis=0)
    delta=mat[:,[6,8,9]]-mat[:,7:8]
    rng=np.random.default_rng(2802)
    bootstrap=[]
    for _ in range(100):
        idx=rng.integers(len(mat),size=(100,len(mat)))
        bootstrap.extend(delta[idx].sum(1)/mat[idx,0].sum(1)[:,None])
    ci=np.percentile(bootstrap,[2.5,97.5],axis=0)
    return dict(sources=len(sources),counts=values[:6].astype(np.int64).tolist(),
                bpb=dict(zip(ALL,(values[6:]/values[0]).tolist())),
                effects={m:dict(delta=float(delta[:,j].sum()/values[0]),wins=int((delta[:,j]>0).sum()),
                         interval=ci[:,j].tolist()) for j,m in enumerate(['base','recent','cap.wrong'])})
def analyze(rows,cases,segments,cross):
    long=[i for i,(a,b) in enumerate(cases) if a[5]-a[4]>=21]
    groups={}
    ci={}
    for k in ['natural','context']:
        for tag,selection in [('all',range(len(cases))),('long',long),('short',[i for i,x in enumerate(cases) if x[0][5]-x[0][4]<21]),
                              ('strict',[i for i in long if i not in cross])]:
            name=k+'_'+tag
            groups[name],net=pair_stats([rows[k][i] for i in selection])
            if tag=='long':ci[name]=boot(net)
    pairs=get('binding')['pairs']
    for key in ('base','gen','reverse','comp','main'):
        fixed=[r for r,(group,*_) in zip(rows['fixed'],pairs,strict=True) if group==key or key=='main' and group in ('reverse','comp')]
        groups['fixed_'+key]=pair_stats(fixed)[0]
    text={name:corpus(sets,rows,segments) for name,sets in [('first',['first']),('second',['second']),('both',['first','second'])]}
    terms=groups['natural_long']['models']
    passed=all(ci['natural_long'][k]['delta']>=.01 and ci['natural_long'][k]['interval'][0]>0 for k in ['base','recent'])
    passed=passed and terms['cap']['margin']>terms['cap.wrong']['margin']
    passed=passed and all(text[k]['effects']['base']['delta']>=-.001 for k in ('first','second')) and text['both']['effects']['base']['delta']>=0
    return dict(groups=groups,ci=ci,text=text,passed_before_speed=passed)
def rawdata():
    info=read28('score')
    path=R28/'rows.gz'
    assert digest(path)==info['sha']
    return json.loads(gzip.decompress(path.read_bytes()))
def main():
    t=cpu()
    src=sources28(HERE28/'analyze.py',HERE28/'score.py',R28/'score.json',R28/'fresh.json',RES/'binding.json')
    rows=rawdata()
    cases=restore('pairs')
    segments=restore('segments')
    assert digest(DATA)==TRAIN_SHA
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mem:
        cross=[i for i,pair in enumerate(cases) if any(mem[a[2]+a[3]+1:a[2]+a[4]].lower()==mem[b[2]+b[5]:b[2]+b[6]].lower()
                for a,b in (pair,pair[::-1]))]
    values=analyze(rows,cases,segments,cross)
    print('cross',len(cross),values['ci'],values['text']['both'],values['passed_before_speed'])
    for k in ['natural_long','fixed_reverse','fixed_comp']:print(k,values['groups'][k])
    verify(src)
    record('summary',dict(sources=src,cross=cross,**values,cpu_ns=cpu()-t))
if __name__=='__main__':main()
