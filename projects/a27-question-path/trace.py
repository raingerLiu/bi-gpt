from sample import *
FLAG=['near4','nearword','far4','farword','near','far','history','long','tree','base','raw','term','sum','delta','q','unpacked','skip']
def summarize(rows):
    n=len(rows)
    result={'n':n}
    for idx,name in [(0,'all'),(1,'start')]:
        flags=Counter()
        for r in rows:
            m=r[idx]
            for j,k in enumerate(FLAG):flags[k]+=bool(m&(1<<j))
            flags['same_inputs']+=not (m&((31<<4)|(1<<16)))
            if m&(1<<14):assert m&((31<<4)|(1<<16))
        result[name]=dict(flags)
    for start,name in [(6,'deployed'),(10,'unpacked')]:
        diffs=np.array([[r[start+2]-r[start],r[start+1]-r[start+3]] for r in rows])
        result[name]=dict(both=int((diffs>0).all(1).sum()),wrong=int((diffs<0).all(1).sum()),
                          tie=int((diffs==0).all(1).sum()),mean=float(diffs.mean()))
    result['swap']=sum((r[14]-r[6])+(r[15]-r[9]) for r in rows)/2/n
    result['branch']=dict(pos=sum(r[4]>=0 and r[5]>0 for r in rows),neg=sum(r[4]>=0 and r[5]<0 for r in rows),
                          tie=sum(r[4]>=0 and r[5]==0 for r in rows),missing=sum(r[4]<0 for r in rows))
    return result

def main():
    t=cpu()
    src=sources(*model_files(),P27/'sample.py',P27/'trace.py',P27/'src/trace.cpp',R27/'sample.json',RES/'binding.json',
                RES/'full.json',A26/'binding.py',A26/'qa.py',*PATHS)
    verify_models(['many'])
    assert digest(DATA)==TRAIN_SHA
    compile27('trace')
    cases=unzip('pairs',check27('sample')['sha'])
    args=model_args('many')
    ids,historical=zip(*old())
    metrics={}
    logs={}
    raw={}
    for k,items in [('fixed',historical),('isolated',natural(cases)),('context',natural(cases,True))]:
        write_pairs(W/(k+'.in'),items)
        trace=W/(k+'.q16')
        output=invoke(9,W/'trace',*args[:3],args[4],OUT/'many/net.near',OUT/'many/net.far',W/(k+'.in'),trace)
        logs[k]=dict(sha=digest(trace),n=trace.stat().st_size//2)
        arr=[line.split() for line in output.splitlines()]
        rows=[[ *map(int,v[:6]),*map(float,v[6:])] for v in arr]
        raw[k]=rows
        assert all(len(x)==16 and not x[0]&(1<<8) for x in rows)
        if k=='fixed':
            z=get('binding')
            for row,(_, *keys) in zip(rows,z['pairs'],strict=True):
                for val,key in zip(row[6:10],keys,strict=True):
                    assert abs(z['models']['many']['loss'][key]-val)<1e-12,key
            for g in ['base','gen','reverse','comp','primary']:
                metrics[g]=summarize([r for r,i in zip(rows,ids) if (i[0] in ('reverse','comp') if g=='primary' else i[0]==g)])
        else:
            assert len(rows)==len(cases)
            metrics[k]=summarize(rows)
            for lo,hi in [(11,15),(16,20),(21,40)]:
                metrics[k+str(lo)]=summarize([r for r,(a,_) in zip(rows,cases) if lo<=a[5]-a[4]<=hi])
    verify_models(['many'])
    verify(src)
    save27('trace',dict(sources=src,logs=logs,sha=zipped('rows',raw),metrics=metrics,cpu_ns=cpu()-t))
    print(logs)
    for k in ['primary','isolated','context']:print(k,metrics[k])
if __name__=='__main__':main()
