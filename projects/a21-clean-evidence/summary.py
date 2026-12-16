"""Combine the two frozen streams, manual reviews and sensitivity controls."""
from common21 import *
from measure import schema
import re


def classifications():
    current={}
    reasons={}
    for s in (HERE/'review.tsv').read_text().splitlines():
        k,t,why=s.split('\t')
        i=int(k)
        assert i not in reasons and why
        reasons[i]=why
        for j,c in enumerate(t.strip('-'),1):
            assert c in 'YPNC'
            current[f'{i:02}.{j}']=c
    assert set(reasons)==set(range(1,53))
    original={}
    ledger=get('ledger')
    for sample in ledger['samples']:
        if sample['reuse']:original[sample['reuse']]=current[sample['id']]
    for s in (HERE/'review_original.tsv').read_text().splitlines():
        k,c,why=s.split('\t')
        assert k.zfill(4) not in original and c in 'YPNC' and why
        original[k.zfill(4)]=c
    assert set(original)=={t['id'] for t in get('samples')['selected']}
    assert set(current)=={t['id'] for t in ledger['samples']}
    assert all(a==b for a,b,*_ in get('final')['samples'])
    return current,original,reasons


def tally(tags,groups):
    result=dict(samples=len(tags),counts=dict(Counter(tags.values())),supported=[],questions=0)
    for i,g in enumerate(groups,1):
        if any(c=='Y' and k.startswith(f'{i:02}.') for k,c in tags.items()):
            result['supported'].append(i)
            result['questions']+=len(g['ids'])
    return result


def summarize(level,groups):
    misses=[[],[],[],[]]
    for i,g in enumerate(groups):
        for k,ids in enumerate(misses):
            if max(level['counts'][a][k] for a in g['answers'])<20:ids.extend(g['ids'])
        r=level['groups'][i]
        assert r['docs']==sorted(r['docs'],reverse=True)
        assert len(r['examples'])==min(3,r['docs'][3])
    return dict(below=misses,passed=[108-len(z) for z in misses],
                stages=[sum(t['docs'][k]>0 for t in level['groups']) for k in range(4)],
                berlin=level['counts']['berlin wall'])


def assemble():
    original=get('coverage')
    info=get('freeze')
    line=get('lines')
    contrast=get('contrast')
    result=get('final')
    groups=schema()
    assert original['schema']==groups
    cur,old,why=classifications()
    qs={v['id']:v for p in QA for v in rows(p)}
    in_prompt=[k for k,r in qs.items() if any(re.search(r'(?<![a-z0-9])'+re.escape(x)+r'(?![a-z0-9])',
               r['q'].lower()) for x in r['answers'])]
    by_stage={'raw':original['levels']['raw'],'exact':contrast['result'],'whole':original['levels']['all'],
              'paragraph':line['modes']['line_exact']['result'],'final':result['results']['all']}
    body={'raw':info['counts']['eligible_bytes'],'exact':contrast['size']['bytes'],'whole':info['counts']['bytes'],
          'paragraph':line['modes']['line_exact']['stats']['bytes'],'final':result['levels']['all']['bytes']}
    main={k:dict(bytes=body[k],**summarize(t,groups)) for k,t in by_stage.items()}
    scale={k:dict(**m,**summarize(result['results'][k],groups)) for k,m in result['levels'].items()}
    cards=[]
    for i,g in enumerate(groups,1):
        label=f'{i:02}.'
        v=by_stage['final']
        records=[dict(id=k,verdict=cur[k],row=row,offset=pos,size=n)
                 for k,other,row,pos,n in result['samples'] if k.startswith(label)]
        cards.append(dict(index=i,**g,questions=[qs[z]['q'] for z in g['ids']],
                  counts={a:v['counts'][a] for a in g['terms']},
                  stages={k:x['groups'][i-1]['docs'] for k,x in by_stage.items()},
                  prefix={k:max(x['counts'][a][0] for a in g['answers']) for k,x in result['results'].items()},
                  description=why[i],records=records,support=any(t['verdict']=='Y' for t in records)))
    return dict(modes=main,scale=scale,cards=cards,leads=in_prompt,whole=tally(old,groups),final=tally(cur,groups))


if __name__=='__main__':
    start=cpu()
    names=['freeze','coverage','samples','independent','contrast','lines','ledger','final','restore']
    src=hashes(HERE/'summary.py',HERE/'review.tsv',HERE/'review_original.tsv',*QA,
               *[RES/f'{k}.json' for k in names])
    for k in names:verify(get(k)['sources'])
    out=assemble()
    for k in ('whole','final','leads'):print(k,out[k])
    print(out['modes'])
    save('summary',dict(sources=src,**out,cpu_ns=cpu()-start))
