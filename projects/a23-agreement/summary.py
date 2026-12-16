from freeze import *
from grade_retrieval import labels,official
from expand import table
from statistics import mean,median

MODES=['single','wrong','main','local_wrong','local','agree_wrong','agree']


def snapshot():
    a,b=load('graded'),get('graded')
    f=load('frozen')
    items=[]
    judge={}
    for stage,path in ((a,A22),(b,P)):
        first,second=[table(path/t) for t in ('review.tsv','tests/second.tsv')]
        assert set(first)==set(second)==set(range(len(stage['order'])))
        for i,key in enumerate(stage['order']):
            assert key not in judge
            judge[key]=[first[i][0],second[i][0]]
    for q,r,s,diag in zip(labels(),a['records'],b['records'],get('audit')['checks'],strict=True):
        assert r['id']==s['id']==q['id'] and r['leak']==s['leak']==official(q,q['q'])[1]
        row=dict(id=r['id'],q=q['q'],leak=r['leak'],arms={},diag=diag)
        for k,refs in {**r['arms'],**s['arms']}.items():
            assert len(refs)==5
            cells=[]
            for rank,v in enumerate(refs):
                ratings=''.join(judge.get(v['key'],'--'))
                assert ratings!='--' or (rank and not v['hits'][2])
                cells.append([*v['hits'][:2],int(ratings=='YY'),int('Y' in ratings),v['source'],v['offset'],ratings])
            row['arms'][k]=cells
        items.append(row)
    return dict(items=items,pairs=[p[:2] for p in f['pairs']],modes=MODES)


def measure(row,key,col=2,n=5):
    return int(any(v[col] for v in row['arms'][key][:n]))


def totals(rows):
    return {k:[[sum(measure(r,k,col,n) for r in rows) for n in (1,3,5)] for col in range(4)] for k in MODES}


def pairs(data,k,col=2):
    rows=data['items']
    swap='swap' if k=='main' else k
    return [sum(measure(rows[i],swap+str(j) if wrong else k,col)*measure(rows[j],swap+str(i) if wrong else k,col)
                for i,j in data['pairs']) for wrong in (False,True)]


def main():
    s=snapshot()
    for v in (s['items'],s['items'][:55],s['items'][55:]):
        for clean in (False,True):
            rows=[r for r in v if not (clean and r['leak'])]
            print('n',len(rows))
            for k,z in totals(rows).items():print(k,*z)
            print('diagnostics',[(j,sum(x['diag'][j][1] for x in rows)) for j in ['max_hits','word_hit']])
            print('gain/loss',Counter(measure(x,'agree')-measure(x,'local') for x in rows))
    for k in ('main','local','agree'):
        print(k,pairs(s,k),[x['q'] for x in s['items'][:11] if measure(x,k)])
    checks=get('audit')['checks']
    for k in ['changed_first','changed_five','dedup_hit','word_sources','n','sources','top5_sources']:
        v=[r[k] for r in checks]
        print(k,sum(v),min(v),max(v),v.count(1))
    for p in (load('frozen')['times'][::2],load('frozen')['times'][1::2],get('frozen')['times']):
        v=sum([x['ns'] for x in p],[])
        print([x['log'] for x in p],mean(v),median(v),sorted(v)[307])
    for i,r in enumerate(s['items']):
        if measure(r,'agree') or r['diag']['word_hit'][1]:
            print(i,r['id'],r['q'],measure(r,'agree'),r['diag']['word'],r['diag']['word_hit'][1])


if __name__=='__main__':main()
