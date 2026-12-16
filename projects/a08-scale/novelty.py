"""Measure improvement by exact suffix seen in training, without using the target."""
from concurrent.futures import ThreadPoolExecutor
import gzip, json
from fit import RES, HERE, OUT, cpu, build, digest, load, invoke, verify, hashes, CORES
from score import GROUPS


def main():
    start=cpu()
    fit,data,score=map(load,['fit','data','score'])
    verify(fit['sources'])
    verify(score['sources'])
    src=hashes([HERE/'novelty.py',HERE/'tests/novelty.cpp',RES/'score.json'])
    build('novelty','tests/novelty.cpp')

    def work(t):
        seed=t['seed']
        names=['near.512','wide.512']
        inputs=[OUT/f'{seed}.{k}' for k in names]+[OUT/f'{seed}.stream']+[OUT/f'{g}.eval' for g in GROUPS]
        assert [digest(p) for p in inputs]==[t['runs'][k]['sha'] for k in names]+[
              data['seeds'][str(seed)]['stream']]+[data['datasets'][g] for g in GROUPS]
        rows=invoke(t['core'],'./novelty',*inputs).splitlines()
        assert len(rows)==1116
        return seed,[[[int(c[j]),float(c[j+1]),float(c[j+2])] for j in range(0,27,3)]
                     for c in map(str.split,rows)]

    with ThreadPoolExecutor(len(CORES)) as ex:
        results=dict(ex.map(work,fit['trials']))
    assert digest(RES/'docs.json.gz')==score['docs']
    for t in json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes())):
        docs=results[t['seed']]
        sub=docs[:605] if t['group']=='dev' else docs[605:]
        assert len(sub)==len(t['counts'])
        for i,bins in enumerate(sub):
            assert sum(b[0] for b in bins)==sum(t['counts'][i])
            for j,k in enumerate(['near.512','wide.512']):
                assert abs(sum(b[1+j] for b in bins)-sum(t['loss'][k][i]))<1e-5
    dst=RES/'suffix.json.gz'
    dst.write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0))
    meta=dict(sources=src,sha=digest(dst),cpu_ns=cpu()-start)
    (RES/'novelty.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(meta)


if __name__=='__main__':
    main()
