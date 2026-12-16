"""Post hoc only: quantify how much of the contrast survives a 44-name list."""
from analyze import *
def matrix(rows):
    qs=[q for q in bank()['reverse'] if q['kind']=='capital']
    ids=[q['id'] for q in qs]
    assert len(set(q['answers'][0] for q in qs))==len(qs)==44
    a=np.full((4,44,44),np.nan)
    for row,(g,*keys) in zip(rows,get('binding')['pairs'],strict=True):
        if g!='reverse':continue
        for z,key in enumerate(keys):
            i,j=map(ids.index,key.split('/'))
            v=np.array(row[7+z::4])
            if not np.isnan(a[:,i,j]).any():assert np.array_equal(a[:,i,j],v)
            a[:,i,j]=v
    assert np.isfinite(a).all()
    tables={}
    for j,m in enumerate(ALL):
        for name,b in [('raw',a[j]),('gain',a[j]-a[0])]:
            rank=[]
            for i,row in enumerate(b):
                chosen=np.flatnonzero(row==row.min())
                rank.append(dict(best=int(chosen[0]) if len(chosen)==1 else -1,
                                 ahead=int((row<row[i]).sum()),equal=int((row==row[i]).sum())))
            tables[m+'_'+name]=dict(rank=rank,correct=sum(v['best']==i for i,v in enumerate(rank)))
    return tables,qs
def main():
    t=cpu()
    src=sources28(HERE28/'choice.py',R28/'score.json',R28/'summary.json',RES/'binding.json',*PATHS)
    tables,qs=matrix(rawdata()['fixed'])
    print({k:(v['correct'],Counter(x['best'] for x in v['rank']).most_common(2)) for k,v in tables.items()})
    print([(i,x['entity'],x['answers'][0],tables['cap_gain']['rank'][i]['best']) for i,x in enumerate(qs)][:12])
    verify(src)
    record('choice',dict(sources=src,tables=tables,questions=qs,cpu_ns=cpu()-t))
if __name__=='__main__':main()
