from concurrent.futures import ThreadPoolExecutor
from common import *
import gzip


def run_score(fit,meta,s,group,core):
    validate(s)
    files={}
    for d in fit['trials'][str(s)].values():
        for k,h in d['sha'].items():
            p=OUT/f'{s}.{"long." if k in ("wrong","null") else ""}{k}'
            assert digest(p)==h
            files[p]=h
    path=(OLD if group=='dev' else OUT)/f'{group}.eval'
    assert digest(path)==meta['sha']
    raw=run(core,'./score',OLD/f'{s}.64',OUT/str(s),path,meta['size'])
    docs=[]
    for line in raw.splitlines():
        row=line.split()
        assert len(row)%11==0
        docs.append([[*map(int,row[i:i+5]),*map(float,row[i+5:i+11])] for i in range(0,len(row),11)])
    assert len(docs)==meta['docs']
    validate(s)
    assert all(digest(p)==v for p,v in files.items())
    if group=='dev':
        src=read(A14/'results/score.json')
        path14=A14/'results/docs.json.gz'
        assert digest(path14)==src['sha']
        old=next(t for t in json.loads(gzip.decompress(path14.read_bytes())) if t['seed']==s and t['group']=='dev')
        for i,key in enumerate(['64.8192','64.4096']):
            for doc,before in zip(docs,old['scores'][key]['on'],strict=True):
                assert abs(sum(a[5+i] for a in doc)-sum(before))<1e-9*sum(a[1] for a in doc)
    print(s,group,'complete',flush=True)
    return dict(seed=s,group=group,docs=docs)


def aggregate(docs):
    stats={}
    bins=[v for row in docs for v in row]
    for name,mask,value in [('all',0,0),('long',1,1),('short',2,2),('miss',1,0),
                            ('both_agree',11,3),('conflict',8,8),('long_only',3,1),
                            ('doc',4,4),('no_doc',4,0),('long_doc',5,5),('long_no_doc',5,1)]:
        sub=[a for a in bins if a[0]&mask==value]
        n=sum(a[1] for a in sub)
        if n:
            stats[name]=dict(n=n,hits=[sum(a[i] for a in sub) for i in [2,3,4]],
                         **{arm:sum(a[5+j] for a in sub)/n for j,arm in enumerate(ARMS)})
    return stats


def main():
    start=cpu()
    pilot=sys.argv[1:]==['pilot']
    assert pilot or sys.argv[1:]==['freeze']
    name='pilot-fit' if pilot else 'fit'
    fit=load(name)
    verify(fit['sources'])
    sources=[HERE/'src/score.cpp',HERE/'score.py',RES/(name+'.json'),A14/'results/score.json']
    groups=dict(dev=read(A14/'results/data.json')['groups']['dev'])
    if not pilot:
        sources+=[RES/'data.json']
        groups.update(hold=load('data')['hold'])
    src=hashes(sources)
    build('score')
    if pilot:
        trials=[run_score(fit,groups['dev'],900,'dev',1)]
    else:
        prev=load('pilot')
        verify(prev['sources'])
        check=RES/'pilot.json.gz'
        assert digest(check)==prev['sha']
        trials=json.loads(gzip.decompress(check.read_bytes()))
        def work(i):
            return [run_score(fit,m,s,g,(1,9)[i]) for s in SEEDS[i::2] for g,m in groups.items()
                    if (s,g)!=(900,'dev')]
        with ThreadPoolExecutor(2) as ex:trials+=sum(ex.map(work,[0,1]),[])
    verify(src)
    title='pilot' if pilot else 'score'
    path=RES/(title+'.json.gz')
    path.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    out=dict(sources=src,arms=ARMS,sha=digest(path))
    if pilot:
        parts=aggregate(trials[0]['docs'])
        a=parts['all']
        out.update(parts=parts,advance=a['long']<min(a['big'],a['short']))
        print(out['advance'],parts['all'],parts['conflict'],flush=True)
    save(title,dict(out,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
