from evaluate import *

def decode(v,key,dtype='u1'):
    return np.frombuffer(bytes.fromhex(v[key]),dtype)

def measures(data,n,body=False):
    y=[np.frombuffer(bytes.fromhex(x),'u1')[:n] for x in data['labels']]
    f=decode(data,'frequency','<i4')[:n]
    p=decode(data,'prefix').reshape(-1,4)[:n]
    result=dict(n=n,correct=[int((y[0]>=i).sum()) for i in range(1,4)],
          live=[int((decode(data,'bits')[:n]>=i).sum()) for i in range(1,25)],
          exact=[int((decode(data,'exact')[:n]>=i).sum()) for i in (8,16,24)],
          distinct=len(set(map(bytes,p))),unseen=int((f==0).sum()),rare=int((f<10).sum()),
          visits=data['visits']/len(decode(data,'bits')),edges=data['edges']/len(decode(data,'bits')))
    if body:
        result['actual_unseen']=int((decode(data,'actual_frequency','<i4')[:n]==0).sum())
        return result
    result['swapped']=[int((y[1]>=i).sum()) for i in range(1,4)]
    result['net']=[(a-b)/n for a,b in zip(result['correct'],result['swapped'])]
    result['both']=int((y[0].reshape(-1,2)==3).all(1).sum())
    result['both_swapped']=int((y[1].reshape(-1,2)==3).all(1).sum())
    result['changed']=int((p[0::2]!=p[1::2]).any(1).sum())
    return result

def paired(records,n):
    weights=[]
    for m in MODES:
        a,b=[np.frombuffer(bytes.fromhex(x),'u1')[:n] for x in records[m]['natural']['labels']]
        weights.append(((a==3).astype(int)-(b==3)).reshape(-1,2).sum(1))
    net=np.stack(weights,axis=1)
    data=net[:,2:3]-net
    rng=np.random.default_rng(2901)
    values=[]
    for _ in range(200):
        draws=rng.integers(len(net),size=(50,len(net)))
        values.extend(data[draws].sum(1)/n)
    ci=np.percentile(values,[2.5,97.5],axis=0)
    return {k:dict(interval=ci[:,j].tolist(),delta=float(data[:,j].sum()/n)) for j,k in enumerate(MODES)}

def analyze(records,info):
    n=info['long']*2
    result={group:{m:measures(records[m][tag],count,group=='body') for m in MODES}
            for group,tag,count in [('all','natural',2*info['n']),('long','natural',n),('body','body',info['body'])]}
    intervals=paired(records,n)
    lg=result['long'];b=result['body']
    tests=dict(positive=lg['mix']['net'][2]>0,own=lg['mix']['correct'][2]>=lg['plain']['correct'][2],
            body=(b['plain']['correct'][2]-b['mix']['correct'][2])/info['body']<=.01)
    for m in ('plain','recent','wrong'):tests[m]=intervals[m]['interval'][0]>0 and intervals[m]['delta']>=.002
    return dict(summary=result,tests=tests,ci=intervals)
def main():
    start=cpu()
    src=sources29(P29/'analyze.py',R29/'eval.json',R29/'data.json')
    data=check29('data')
    cases=unpack('sources',data['sha'])['cases']
    assert all((a[5]-a[4]>=21)==(i<data['long']) for i,(a,b) in enumerate(cases))
    result=analyze(unpack('records',check29('eval')['sha']),data)
    for m in MODES:
        v=result['summary']['long'][m]
        b=result['summary']['body'][m]
        print(m,v['correct'],v['swapped'],v['both'],v['both_swapped'],v['unseen'],b['correct'],b['unseen'])
    print(result['ci'],result['tests'])
    verify(src)
    write29('analysis',dict(sources=src,**result,cpu_ns=cpu()-start))
if __name__=='__main__':main()
