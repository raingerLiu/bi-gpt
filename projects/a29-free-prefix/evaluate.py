from kit29 import *
from static_table import static_answer

def output(m,tag,log):
    path=W29/(m+'.'+tag+'.out')
    trace=W29/(m+'.'+tag+'.live')
    assert digest(path)==log['sha'] and digest(trace)==log['trace']
    n=64 if tag=='qa' else 4
    data=np.fromfile(path,dtype=np.dtype([('buf','u1',(n,)),('stats','<i8',(4,))]))
    live=np.memmap(trace,mode='r',dtype='<u4').reshape(-1,288)
    assert len(data)==len(live)==log['log'][0]
    assert np.all(live[:,:32]<=8) and np.all(live[:,:32]>0)
    assert np.array_equal(live[:,:31].sum(1)+1,data['stats'][:,2])
    assert np.all((data['stats'][:,2]<=256)&(data['stats'][:,2]*2>=data['stats'][:,3]))
    first4=data['buf'][:,:4].copy().view('>u4').reshape(-1)
    assert np.array_equal(first4,live[:,-8])
    return data,live

def survive(live,bytes4,fold):
    targets=np.frombuffer(bytes4,dtype='>u4').astype(np.uint32)
    assert len(targets)==len(live)
    count=np.zeros(len(live),dtype='u1')
    for i in range(24):
        shift=31-i
        mask=(0xdfdfdfdf if fold else 0xffffffff)>>shift
        good=((live[:,32+i*8:40+i*8]^(targets[:,None]>>shift))&mask)==0
        good&=np.arange(8)<live[:,i:i+1]
        now=np.any(good,axis=1)
        assert not np.any(now&(count<i))
        count+=now
    return count

def load_truth():
    data=check29('data')
    refs=unpack('sources',data['sha'])
    assert digest(DATA)==TRAIN_SHA
    target=[y[:3] for p in natural(refs['cases']) for y in p[2:]]
    assert all(len(v)==3 and v.isalpha() for v in target)
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mem:
        body=[mem[x+i:x+i+4] for s,d,x,i in refs['body']]
    return refs,b''.join(x+b'\0' for x in target),b''.join(body)

def corpus_counts():
    # Count raw three-byte prefixes with no cross-segment occurrences.
    check('data','base','cal')
    counts=np.zeros(1<<24,dtype=np.int32)
    for k in ('base','cal'):
        buf=np.frombuffer((D/k).read_bytes(),dtype=np.uint8)
        for i in range(0,len(buf)-2,1<<21):
            v=buf[i:i+(1<<21)+2].astype(np.int32)
            t=(v[:-2]<<16)|(v[1:-1]<<8)|v[2:]
            np.add.at(counts,t[(v[:-2]!=0)&(v[1:-1]!=0)&(v[2:]!=0)],1)
    return counts

def main():
    start=cpu()
    src=sources29(P29/'evaluate.py',R29/'data.json',R29/'freeze.json',A27/'sample.py',A26/'qa.py',
                  R28/'qa.json',ROOT/'shared/evaluation/answer_audit.py',ROOT/'shared/baseline/static_table.py',*PATHS)
    frozen=check29('freeze')
    refs,target,body=load_truth()
    counts=corpus_counts()
    qs=bank()
    flat=sum(qs.values(),[])
    qa={'static':{q['id']:static_answer(q['q']) for q in flat}}
    raw={};summary={};diagnostics={}
    for m in MODES+['cold']:
        raw[m]={};diagnostics[m]={}
        for tag,log in frozen['logs'][m].items():
            data,live=output(m,tag,log)
            arr=data['buf']
            diagnostics[m][tag]=[dict(hex=bytes(row['buf'][:4]).hex(),stats=row['stats'].tolist()) for row in data[:24]]
            v=dict(visits=int(data['stats'][:,2].sum()),edges=int(data['stats'][:,3].sum()),
                   prefix=arr[:,:4].tobytes().hex())
            raw[m][tag]=v
            if tag=='qa':
                qa[m]={q['id']:bytes(r).decode() for q,r in zip(flat,arr,strict=True)}
                assert all(len(x.encode())==64 for x in qa[m].values())
            else:
                truth=target if tag=='natural' else body
                v['bits']=survive(live,truth,tag=='natural').tobytes().hex()
                v['exact']=survive(live,truth,False).tobytes().hex()
                start3=arr[:,:4].copy().view('>u4').reshape(-1)>>8
                v['frequency']=counts[start3].astype('<i4').tobytes().hex()
                if tag=='body':v['actual_frequency']=counts[np.frombuffer(truth,'>u4')>>8].astype('<i4').tobytes().hex()
    scores=grades(qs,qa)
    for k,z in scores.items():print(k,{m:[len(v['substring']),len(v['bounded']),v['distinct']] for m,v in z.items()})
    # Archive match indicators, not ground truth website text.
    for m in MODES:
        for tag,y in [('natural',target),('body',body)]:
            v=raw[m][tag]
            pred=bytes.fromhex(v['prefix'])
            pred.decode()
            labels=[]
            for z in [y] if tag=='body' else [y,b''.join(y[i+4:i+8]+y[i:i+4] for i in range(0,len(y),8))]:
                a,b=(pred,z) if tag=='body' else (pred.lower(),z.lower())
                depth=np.cumprod((np.frombuffer(a,'u1')==np.frombuffer(b,'u1')).reshape(-1,4)[:,:3],axis=1).sum(1)
                labels.append(depth.astype('u1').tobytes().hex())
            v['labels']=labels
            own=np.frombuffer(bytes.fromhex(labels[0]),'u1')
            assert np.all(own*8<=np.frombuffer(bytes.fromhex(v['bits']),'u1'))
        top=raw[m]['natural']
        n=read29('data')['long']*2
        print(m, [int((np.frombuffer(bytes.fromhex(x),'u1')[:n]>=3).sum()) for x in top['labels']],
              int((np.frombuffer(bytes.fromhex(top['bits']),'u1')[:n]==24).sum()),
              int((np.frombuffer(bytes.fromhex(raw[m]['body']['labels'][0]),'u1')==3).sum()))
    verify(src)
    write29('eval',dict(sources=src,qa=qa,scores=scores,sha=archive('records',raw),sample=diagnostics,cpu_ns=cpu()-start))
if __name__=='__main__':main()
