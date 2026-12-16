from analyze import *
import re
LETTERS=re.compile(rb'[A-Za-z]+')
def selected(prefix):
    return next((m[0].lower() for m in reversed(list(LETTERS.finditer(prefix)))
                 if m.start()>0 and m.end()<len(prefix) and 3<=len(m[0])<=24 and m[0][:1].isupper()),b'')

def counts(keys,path):
    # Count actual byte runs at a word start. Include two following bytes in the window test.
    result=Counter()
    for buf in path.read_bytes().split(SEP)[:-1]:
        prev=0
        key=b''
        for m in LETTERS.finditer(buf):
            n=m.end()-m.start()
            if key and n>=3 and m.start()+2-prev<64:
                w=m[0][:3].lower()
                if w in keys[key]:result[(key,w)]+=1
            if m.start() and 3<=n<=24 and m[0][:1].isupper():
                prev=m.start()
                k=m[0].lower()
                key=k if k in keys else b''
    return result

def summary(rows):
    def one(group):
        n=len(group)
        return dict(n=n,success=sum(r[0] for r in group),excluded=sum(r[1] for r in group),
                    search_loss=sum(not r[0] and not r[1] for r in group),real_seen=sum(r[3]>0 for r in group),
                    swap_seen=sum(r[4]>0 for r in group),not_live=sum(r[2]<24 for r in group),
                    cal_seen=sum(r[5]>0 for r in group),before8=sum(r[2]<8 for r in group),
                    strong=sum(r[3]>r[4] for r in group),weak=sum(r[3]<r[4] for r in group))
    return {key:one([r for r in rows if fn(r)]) for key,fn in [
        ('all',lambda r:True),('seen',lambda r:r[3]>0),('novel',lambda r:r[3]==0),
        ('lead',lambda r:r[3]>r[4]),('miss',lambda r:r[2]<24),
        ('unblocked',lambda r:r[6]),('occluded',lambda r:not r[6])]}

def main():
    t=cpu()
    src=sources29(P29/'bound.py',P29/'BOUND.md',P29/'src/bound.cpp',P29/'src/beam.hpp',R29/'eval.json',
                  R29/'analysis.json',R29/'data.json',R29/'freeze.json')
    pinned()
    check('data','base','cal')
    data=check29('data')
    rows=unpack('sources',data['sha'])['cases'][:data['long']]
    assert all(a[5]-a[4]>=21 for a,b in rows)
    frozen=check29('freeze')['logs']['mix']['natural']
    predicted,_=output('mix','natural',frozen)
    top=unpack('records',check29('eval')['sha'])['mix']['natural']
    depth=decode(top,'bits')
    labels=np.frombuffer(bytes.fromhex(top['labels'][0]),'u1')
    path=W29/'posthoc'
    keys=defaultdict(set)
    records=[]
    assert digest(DATA)==TRAIN_SHA
    with path.open('wb') as f:
        for i,(x,y,a,b) in enumerate(natural(rows)):
            assert all(len(u)<=62 for u in (x,y))
            changed=selected(x)!=selected(y)
            for j,(p,actual,swapped) in enumerate([(x,a,b),(y,b,a)]):
                z=2*i+j
                dest=bytes(predicted[z]['buf'])
                assert dest[:3].lower()==actual[:3].lower() or labels[z]<3
                f.write(bytes([len(p)])+p+actual[:3]+dest)
                cue=selected(p)
                assert cue
                targets=(actual[:3].lower(),swapped[:3].lower())
                keys[cue].update(targets)
                records.append((cue,*targets,changed))
    compile29('bound')
    log=invoke(9,W29/'bound',*baseline(),W28/'cap',path)
    observed=counts(keys,D/'base')
    cal=counts(keys,D/'cal')
    score=[]
    for i,((cue,a,b,changed),line) in enumerate(zip(records,log.splitlines(),strict=True)):
        c,old,prefix,c2,old2,best,excluded=map(int,line.split())
        assert [c,old]==predicted[i]['stats'][:2].tolist()
        assert prefix.to_bytes(4,'big')==bytes(predicted[i]['buf'])
        assert best.to_bytes(4,'big')[:3].lower()==a and best&255<128
        assert excluded==int((c,old,prefix)<(c2,old2,best)) and not (excluded and labels[i]==3)
        score.append([int(labels[i]==3),excluded,int(depth[i]),observed[cue,a],observed[cue,b],cal[cue,a],int(changed),c,c2])
    result=summary(score)
    print(result,flush=True)
    verify(src)
    write29('bound',dict(sources=src,sha=archive('bound',score),summary=result,cpu_ns=cpu()-t))
if __name__=='__main__':main()
