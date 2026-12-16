"""Use answer strings only after corpus freeze. Never feed retrieval labels into fitting."""
from common21 import *
import re
sys.path.insert(0,str(BANK))
from build_qa import FACTS


def schema():
    groups=[]
    idx=[0,0]
    qs=list(map(rows,QA))
    cues=(HERE/'cues.tsv').read_text().splitlines()
    for (topic,kind,base,gen,answers),line in zip(FACTS,cues,strict=True):
        ids=[]
        for j,questions in enumerate([base,gen]):
            for q in questions:
                record=qs[j][idx[j]]
                assert (record['topic'],record['kind'],record['q'],record['answers'])==(topic,kind,q,answers)
                ids.append(record['id'])
                idx[j]+=1
        assert all(a==a.lower() and a.isascii() for a in answers)
        subj,rel=[x.split('|') for x in line.split('\t')]
        terms=answers+(['mitochondrion','mitochondria'] if 'mitochond' in answers else [])
        groups.append(dict(ids=ids,answers=answers,terms=terms,subject=subj,relation=rel))
    assert len(groups)==52 and idx==[55,53]
    return groups


def measure(p,levels,keys):
    output=iter(run(9,'./count',WORK/'patterns',WORK/'roles',p,*[x['docs'] for x in levels.values()]).splitlines())
    results={}
    for label,meta in levels.items():
        n,b=map(int,next(output).split())
        assert n==meta['docs'] and b==meta['bytes']
        counts={k:list(map(int,next(output).split())) for k in keys}
        groups=[]
        for g in range(52):
            a=list(map(int,next(output).split()))
            assert len(a)==4+3*min(3,a[3])
            groups.append(dict(docs=a[:4],examples=[a[j:j+3] for j in range(4,len(a),3)]))
        results[label]=dict(counts=counts,groups=groups)
    assert not list(output)
    return results


def main():
    start=cpu()
    info=get('freeze')
    verify(info['sources'])
    src=hashes(HERE/'COVERAGE.md',HERE/'cues.tsv',HERE/'measure.py',HERE/'src/count.cpp',
               RES/'freeze.json',BANK/'build_qa.py',*QA)
    groups=schema()
    keys=sorted({x for r in groups for k in ('terms','subject','relation') for x in r[k]})
    (WORK/'patterns').write_text(''.join(k+'\n' for k in keys))
    (WORK/'roles').write_text(''.join(f'{g} {j} {keys.index(k)}\n' for g,r in enumerate(groups)
         for j,label in enumerate(('terms','subject','relation')) for k in r[label]))
    build('count')
    assert digest(WORK/'clean.bin')==info['levels']['all']['sha']
    results=measure(WORK/'clean.bin',info['levels'],keys)
    results.update(measure(WORK/'pool.bin',dict(raw=dict(docs=info['n'],bytes=info['counts']['eligible_bytes'])),keys))
    for label,t in results.items():
        unmet=[(j+1,max(t['counts'][a][0] for a in g['answers'])) for j,g in enumerate(groups)
               if max(t['counts'][a][0] for a in g['answers'])<20]
        print(label,unmet,'near',sum(x['docs'][3]>0 for x in t['groups']))
    verify(src)
    save('coverage',dict(sources=src,schema=groups,levels=results,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
