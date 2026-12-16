"""Post-hoc raw-string census and pooled evidence bounds. No model fitting."""
from rank import *
from itertools import combinations


def summarize(records,training,counts,eligibility):
    result=[]
    for width in [1,2,4]:
        for ids in combinations(range(4),width):
            explicit=defaultdict(Counter)
            for i in ids:
                for k,v,*_ in training[str(i+900)]['rows']:explicit[k][v]+=1
            acc=Counter()
            for j,(k,v,*_) in enumerate(records):
                acc['total']+=1
                known=explicit.get(k)
                seen=bool(known and v in known)
                correct=bool(known and v==min(known,key=lambda w:(-known[w],w)))
                acc['known']+=bool(known)
                acc['explicit']+=seen
                acc['correct']+=correct
                acc['eligible']+=any(eligibility[i][j] for i in ids)
                exact=any(counts[i][j][0] for i in ids)
                folded=any(counts[i][j][1] for i in ids)
                acc['exact']+=exact
                acc['fold']+=folded
                if not known:
                    acc['unknown']+=1
                    acc['possible']+=any(eligibility[i][j] for i in ids)
                    acc['raw']+=exact
                    acc['lower']+=folded
            result.append(dict(pools=[900+i for i in ids],stats=acc))
    return result


def main():
    start=cpu()
    src=sources20(P/'coverage.py',P/'tests/strings.cpp',RESULT/'data.json',RESULT/'summary.json')
    build('strings20',P/'tests/strings.cpp')
    records=get20('data')['records']
    training=unstore('train',load('train')['sha'])
    path=WORK/'gold.txt'
    path.write_text(''.join(e[1]+'\n' for e in records))
    counts=[]
    eligibility=[]
    for s in SEEDS:
        entry=next(t for k in ('pilot','rest') for t in get20(k)['trials'] if t['seed']==s)
        names=WORK/f'{s}.names'
        assert digest(names)==entry['sha']
        index=json.loads(gzip.decompress(names.read_bytes()))
        masks=[int(v in index.get(k,{})) for k,v,*_ in records]
        p=OLD/f'{s}.64.base'
        assert digest(p)==read(A14/'results/data.json')['pools'][str(s)]['levels']['64']['base']
        rows=[list(map(int,r.split())) for r in run(5,TMP/'strings20',p,path).splitlines()]
        assert all(0<=e<=f and (not m or e) for m,(e,f) in zip(masks,rows,strict=True))
        counts.append(rows)
        eligibility.append(masks)
    stats=summarize(records,training,counts,eligibility)
    print(stats)
    verify(src)
    dump('coverage',dict(sources=src,counts=counts,eligible=eligibility,stats=stats,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
