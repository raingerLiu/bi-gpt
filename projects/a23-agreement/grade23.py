"""Only after search outputs are fixed. No judgment or alias enters the search executable."""
from freeze import *
from grade_retrieval import official,labels,MAPPING
import mmap
from random import Random


def main():
    start=cpu()
    stage=get('frozen')
    verify(stage['sources'])
    src=hashes(P/'REVIEW.md',P/'grade23.py',R/'frozen.json',RES/'graded.json',HERE/'grade_retrieval.py',
               ROOT/'shared/evaluation/grade.py',*QA,MAPPING)
    questions=labels()
    fixed=load('frozen')
    old=load('graded')
    known={r['key']:r for t in old['records'] for v in t['arms'].values() for r in v}
    reuse=set(old['order'])
    path=R/'windows.gz'
    assert digest(path)==stage['sha']
    items=json.loads(gzip.decompress(path.read_bytes()))
    with (WORK/'index').open('rb') as f:
        f.seek(16)
        offsets=struct.unpack('<510669I',f.read(4*510669))
    addresses=list(struct.iter_unpack('<III',gzip.decompress(MAPPING.read_bytes())))
    assert digest(DATA)==TRAIN_SHA
    choices=defaultdict(list)
    for i,j,*_ in fixed['pairs']:choices[i].append(j);choices[j].append(i)
    records=[]
    pending={}
    with DATA.open('rb') as f:
        stream=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        for i,(q,before) in enumerate(zip(questions,old['records'],strict=True)):
            assert q['q']==fixed['questions'][i]
            t=dict(id=q['id'],leak=before['leak'],arms={})
            for mode in ['local','agree']:
                for tag,j in [(mode,i),(mode+'_wrong',fixed['wrong'][i])]+[(mode+str(j),j) for j in choices[i]]:
                    found=[]
                    for rank,k in enumerate(items[j][mode][:5]):
                        d,x,y,_,hit,span,*_=items[j]['rows'][k]
                        row,a,b=addresses[d]
                        assert 0<=x<=hit<hit+span<=y<=b-a and y-x<=256
                        buf=stream[offsets[d]+x:offsets[d]+y]
                        text=buf.decode(errors='replace')
                        key=f"{q['id']}.{d}.{x}"
                        info=dict(key=key,source=row,offset=a+x,length=y-x,sha=sha256(buf).hexdigest(),hits=official(q,text))
                        if key in known:assert info==known[key]
                        if key not in reuse and (rank==0 or info['hits'][2]):
                            pending[key]=dict(q=q['q'],text=text)
                        found.append(info)
                    t['arms'][tag]=found
            records.append(t)
    order=list(pending)
    Random(230003).shuffle(order)
    (D/'blind.json').write_text(json.dumps([pending[k] for k in order],ensure_ascii=False))
    print('new',len(order))
    for mode in ('local','agree'):
        print(mode,[[sum(any(v['hits'][col] for v in r['arms'][mode][:k]) for r in records) for k in (1,3,5)] for col in (0,1,2)])
    verify(src)
    put('graded',dict(sources=src,records=records,order=order,cpu_ns=cpu()-start))


if __name__=='__main__':main()
