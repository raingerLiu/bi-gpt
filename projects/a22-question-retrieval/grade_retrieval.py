"""Only used after freezing. No imports of the search implementation."""
from common22 import *
import mmap,random
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import norm,correct
MAPPING=HERE.parent/'a21-clean-evidence/results/final-map.gz'
ARMS=['main','single','wrong']


def labels():
    return [q for p in QA for q in lines(p)]


def official(q,text):
    v=norm(text)
    words=lambda a:norm(a) in v
    bounded=any(words(a) for a in q['answers'])
    extra=bounded or ('mitochond' in q['answers'] and any(words(s) for s in ['mitochondria','mitochondrion']))
    return [int(correct(text,q['answers'])),int(bounded),int(extra)]


def main():
    start=cpu()
    frozen=load('frozen')
    verify(frozen['sources'])
    assert digest(DATA)==TRAIN_SHA
    src=hashes(RES/'frozen.json',HERE/'grade_retrieval.py',ROOT/'shared/evaluation/grade.py',*QA,MAPPING)
    qs=labels()
    assert [q['q'] for q in qs]==frozen['questions']
    addresses=list(struct.iter_unpack('<III',gzip.decompress(MAPPING.read_bytes())))
    idx=WORK/'index'
    assert digest(idx)==load('fit')['sha']
    with idx.open('rb') as f:
        raw=f.read(16)
        n=struct.unpack('<4I',raw)[2]
        offsets=struct.unpack(f'<{n}I',f.read(4*n))
    assert len(addresses)==n-1
    wrong=frozen['wrong']
    pairs={i:set() for i in range(108)}
    for i,j,*_ in frozen['pairs']:pairs[i].add(j);pairs[j].add(i)
    records=[]
    selections={}
    with DATA.open('rb') as infile:
        data=mmap.mmap(infile.fileno(),0,access=mmap.ACCESS_READ)
        for i,q in enumerate(qs):
            leak=official(q,q['q'])[1]
            item=dict(id=q['id'],leak=leak,arms={})
            for k,j in [('main',i),('single',i),('wrong',wrong[i])]+[('swap'+str(j),j) for j in sorted(pairs[i])]:
                arm='0' if k=='single' else str(frozen['width'])
                found=[]
                for rank,(d,x,y,score,pos,span,matches) in enumerate(frozen['results'][arm][j]['rows'],1):
                    row,a,b=addresses[d]
                    assert b-a==offsets[d+1]-offsets[d]-8 and 0<=x<=pos<pos+span<=y<=b-a and y-x<=256
                    buf=data[offsets[d]+x:offsets[d]+y]
                    text=buf.decode(errors='replace')
                    facts=official(q,text)
                    ident=f"{q['id']}.{d}.{x}"
                    ref=dict(key=ident,source=row,offset=a+x,length=y-x,sha=sha256(buf).hexdigest(),hits=facts)
                    # Include the first record of every arm, not just the main method.
                    if rank==1 or facts[2]:
                        if ident not in selections:selections[ident]=dict(q=q['q'],text=text)
                    found.append(ref)
                item['arms'][k]=found
            records.append(item)
        data.close()
    # Hide arm, rank and expected answer from the human review file.
    names=list(selections)
    random.Random(220103).shuffle(names)
    chosen=[selections[k] for k in names]
    (WORK/'blind.json').write_text(json.dumps(chosen,ensure_ascii=False))
    verify(src)
    save('graded',dict(sources=src,records=records,order=names,cpu_ns=cpu()-start))
    print('manual',len(names))
    for k in ARMS:
        print(k,[[sum(any(p['hits'][j] for p in q['arms'][k][:n]) for q in records) for n in [1,3,5]] for j in range(3)])


if __name__=='__main__':main()
